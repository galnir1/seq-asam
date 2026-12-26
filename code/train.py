"""
train.py — One training function per paradigm.

All functions share the same signature pattern:
    train_*(model, loader, optimizer, criterion, scheduler, device, **kwargs)
    → (avg_loss, avg_accuracy)

To add a new training method: add a function here and register it in run.py.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# AWP adaptive beta controller
# ---------------------------------------------------------------------------

class BetaController:
    """Adapts the AWP mixing weight β each epoch using two independent EMA signals.

    Loss in train_awp:  (1-β)·L_nat + β·L_adv

    After each epoch:
        rob_deficit = rob_ema − val_fgsm_acc   (> 0 when robustness is falling)
        nat_deficit = nat_ema − val_nat_acc    (> 0 when natural acc is falling)
        δβ          = lr_beta × (rob_deficit − nat_deficit)
        β           = clip(β + δβ,  β_min, β_max)

    Then both EMAs are updated with the current observations.

    The EMAs self-calibrate to whatever performance level the model reaches, so
    no per-dataset targets are needed.  When robustness deteriorates more than
    natural accuracy (rob_deficit > nat_deficit), β rises toward adversarial
    focus; when natural accuracy deteriorates more, β falls.  When both are
    stable relative to their recent history, β is unchanged.
    """

    def __init__(self, beta_init=0.5, beta_min=0.1, beta_max=0.9,
                 lr_beta=0.05, ema_alpha=0.9):
        self.beta      = float(beta_init)
        self.beta_min  = float(beta_min)
        self.beta_max  = float(beta_max)
        self.lr_beta   = float(lr_beta)
        self.ema_alpha = float(ema_alpha)
        self.nat_ema   = None   # seeded on first call
        self.rob_ema   = None
        self.history   = [self.beta]

    def step(self, val_nat_acc: float, val_fgsm_acc: float) -> float:
        """Return the updated beta to use next epoch."""
        if self.nat_ema is None:
            # First epoch: seed EMAs from observed values; no beta update yet.
            self.nat_ema = val_nat_acc
            self.rob_ema = val_fgsm_acc
            self.history.append(self.beta)
            return self.beta

        # Deficit = how much each metric fell below its recent EMA baseline
        rob_deficit = self.rob_ema - val_fgsm_acc
        nat_deficit = self.nat_ema - val_nat_acc

        self.beta = max(self.beta_min,
                        min(self.beta_max,
                            self.beta + self.lr_beta * (rob_deficit - nat_deficit)))

        # Update EMAs after computing deficits (baseline = history excluding today)
        self.nat_ema = self.ema_alpha * self.nat_ema + (1 - self.ema_alpha) * val_nat_acc
        self.rob_ema = self.ema_alpha * self.rob_ema + (1 - self.ema_alpha) * val_fgsm_acc

        self.history.append(self.beta)
        return self.beta


def quick_fgsm_acc(model, val_batch, criterion, device, eps: float) -> float:
    """FGSM accuracy on one val mini-batch — cheap robustness proxy for BetaController.

    val_batch: a single pre-fetched (imgs, lbls) tuple, not a DataLoader.
    val_loader has shuffle=False, so every call used to fetch the exact same
    first batch anyway -- callers now fetch it once per run (run.py) instead
    of re-iterating a num_workers=8 loader every epoch just to get the same
    batch back (measured ~217ms/call wasted, negligible per-call but real
    across the many epochs x runs this is invoked for).
    Inputs are raw [0,1]; clamp after perturbation to stay in the valid
    pixel range (standard FGSM convention, Goodfellow et al. 2015).
    """
    model.eval()
    imgs, lbls = val_batch
    imgs = imgs.to(device)
    lbls = lbls.squeeze(1).long().to(device)
    imgs = imgs.detach().requires_grad_(True)
    criterion(model(imgs), lbls).backward()
    with torch.no_grad():
        adv   = (imgs + eps * imgs.grad.sign()).clamp(0, 1)
        preds = model(adv).argmax(1)
    acc = (preds == lbls).float().mean().item()
    model.zero_grad()
    model.train()
    return acc


# ---------------------------------------------------------------------------
# SAFER helpers (Gopal et al., ICCV 2025)
# ---------------------------------------------------------------------------

def measure_layer_sharpness(model, loader, criterion, device, eps, pgd_steps=10):
    """Per-module gradient norm of the adversarial loss (Eq. 6 in SAFER).

    Uses a single mini-batch — adds ~0.001% overhead per the paper.
    Returns dict {module_name: cumulative_grad_norm}.
    """
    model.eval()
    alpha = eps * 2.5 / pgd_steps

    imgs, lbls = next(iter(loader))
    imgs = imgs.to(device)
    lbls = lbls.squeeze(1).long().to(device)

    # PGD adversarial example
    adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
    for _ in range(pgd_steps):
        adv.requires_grad_(True)
        criterion(model(adv), lbls).backward()
        with torch.no_grad():
            adv = (imgs + torch.clamp(
                adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()

    # Single backward pass — compute per-param gradient norms
    model.train()
    model.zero_grad()
    criterion(model(adv.detach()), lbls).backward()

    # Aggregate weight + bias of the same module into one sharpness score
    module_sharpness = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        module = name.rsplit(".", 1)[0] if "." in name else name
        module_sharpness[module] = (
            module_sharpness.get(module, 0.0) + param.grad.norm(2).item()
        )

    model.zero_grad()
    return module_sharpness


def select_safer_params(model, module_sharpness, top_k_pct=0.05):
    """Return (selected_param_names, selected_module_names) for top-K% sharpest modules.

    Minimum 2 modules are always selected so freezing is meaningful.
    """
    k = max(2, int(len(module_sharpness) * top_k_pct))
    top_modules = {name for name, _ in sorted(
        module_sharpness.items(), key=lambda x: x[1], reverse=True)[:k]}

    selected_params = {
        pname for pname, _ in model.named_parameters()
        if (pname.rsplit(".", 1)[0] if "." in pname else pname) in top_modules
    }
    return selected_params, top_modules


def _bn_freeze(model):
    """Set BN momentum=0 so running stats are not updated on this forward pass."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = 0


def _bn_unfreeze(model, momentum=0.1):
    """Restore default BN momentum."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = momentum


def train_standard(model, loader, optimizer, criterion, scheduler, device):
    """SGD / Adam — plain gradient descent."""
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.squeeze(1).long().to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_sam(model, loader, optimizer, criterion, scheduler, device):
    """SAM / ASAM / GSAM / WSAM — two-step weight perturbation.
    (CR-SAM needs a third forward pass and its own composed-loss backward;
    see train_crsam() below, not this function.)

    BN running stats are frozen during the perturbed-point forward pass so
    that the corrupted activations at w+ε do not pollute the stats used at
    eval time.  This is critical for ASAM on deep networks (VGG, ViT) where
    the adaptive |w|² scaling produces large perturbations.
    """
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.squeeze(1).long().to(device)

        # First forward — update BN running stats normally
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.first_step(zero_grad=True)   # w → w + ε

        # Second forward at perturbed point — freeze BN stats
        _bn_freeze(model)
        criterion(model(imgs), lbls).backward()
        _bn_unfreeze(model)
        optimizer.second_step(zero_grad=True)  # restore w, descend

        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_crsam(model, loader, optimizer, criterion, scheduler, device):
    """CR-SAM (Wu, Luo & Wunsch, AAAI 2024) — three-point curvature regulariser.

    L^CR-SAM(w) = L^SAM(w) + R_c(w), R_c(w) = alpha*log(D1) + beta*log(D2),
    D1 = L(w+rho*v)+L(w-rho*v)-2L(w), D2 = L(w+rho*v)-L(w-rho*v), v = SAM's
    own ascent direction (paper's Eq. 6-7).

    Cannot compose this as one differentiable expression and call .backward()
    once: first_step()/neg_step()/restore() mutate model parameters in place
    between the three forward passes, which invalidates any earlier pass's
    retained autograd graph (in-place-modified-variable error) the moment a
    later backward tries to use it. Instead each pass's gradient is extracted
    immediately via torch.autograd.grad() (no retained graph needed), and the
    three gradients are combined analytically via the chain rule -- under the
    same "v is frozen w.r.t. w" convention SAM's own second_step() already
    relies on (w+rho*v/w-rho*v are treated as fixed-offset points, so
    d/dw[L(w+rho*v)] = grad_pos etc. directly, no different from how SAM's
    existing descent gradient is already computed):

        d(total_loss)/dw = c_pos*grad_pos + c_neg*grad_neg + c_w*grad_w
        c_pos = 1 + alpha/D1 + beta/D2
        c_neg =     alpha/D1 - beta/D2
        c_w   =  -2*alpha/D1
    """
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    eps_log = 1e-8   # keeps D1/D2 away from 0 if a curvature/gradient term underflows
    params = [p for p in model.parameters() if p.requires_grad]

    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.squeeze(1).long().to(device)

        # Pass 1: clean point w — also gives the ascent direction v
        out    = model(imgs)
        loss_w = criterion(out, lbls)
        grad_w = torch.autograd.grad(loss_w, params, allow_unused=True)
        for p, g in zip(params, grad_w):
            p.grad = g.clone() if g is not None else None
        optimizer.first_step(zero_grad=False)   # w -> w + rho*v, uses the grad just set
        for p in params:
            p.grad = None

        # Pass 2: w + rho*v (== SAM's perturbed point, == L^SAM(w))
        _bn_freeze(model)
        loss_pos = criterion(model(imgs), lbls)
        grad_pos = torch.autograd.grad(loss_pos, params, allow_unused=True)

        # Pass 3: w - rho*v (new point plain SAM never visits)
        optimizer.neg_step()
        loss_neg = criterion(model(imgs), lbls)
        grad_neg = torch.autograd.grad(loss_neg, params, allow_unused=True)
        optimizer.restore()                     # back to original w
        _bn_unfreeze(model)

        Lw, Lpos, Lneg = loss_w.item(), loss_pos.item(), loss_neg.item()
        # abs() before flooring: D1/D2 are finite-difference curvature/asymmetry
        # estimates and are NOT guaranteed positive for a non-convex loss (the
        # paper's own convexity-flavoured derivation assumes D1>=0, which only
        # holds in expectation / near a well-behaved minimum). At this
        # codebase's shared rho=0.4 (well above SAM's own typical 0.05-0.2),
        # a genuinely negative raw value is plausible; flooring it directly at
        # a tiny positive eps would silently flip its sign and explode
        # alpha/D1, beta/D2 by orders of magnitude instead of just guarding
        # log()'s domain -- abs() keeps the magnitude, only the floor guards
        # against a true near-zero value.
        D1 = max(abs(Lpos + Lneg - 2.0 * Lw), eps_log)
        D2 = max(abs(Lpos - Lneg), eps_log)
        c_pos = 1.0 + optimizer.alpha / D1 + optimizer.beta / D2
        c_neg =       optimizer.alpha / D1 - optimizer.beta / D2
        c_w   = -2.0 * optimizer.alpha / D1

        for p, gw, gp, gn in zip(params, grad_w, grad_pos, grad_neg):
            g_total = torch.zeros_like(p)
            if gw is not None: g_total += c_w   * gw
            if gp is not None: g_total += c_pos * gp
            if gn is not None: g_total += c_neg * gn
            p.grad = g_total
        optimizer.second_step(zero_grad=True)    # p already restored to w; apply the gradient

        tot_loss += loss_pos.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_awp(model, loader, optimizer, criterion, scheduler, device,
              eps, gamma, pgd_steps=10):
    """AT-AWP (Wu, Xia & Wang, NeurIPS 2020) — the real Wu et al. mechanism.

    Double-perturbation: per-*layer* weight perturbation v bounded relative
    to that layer's own weight norm (||v_l|| <= gamma*||w_l||, their Eq. 8),
    NOT ASAM's element-wise |w| scaling. Implements their paper's own
    recommended default -- "one iteration for A and one-step for v are
    enough" (Sec. 4.2) -- which collapses their general alternating
    x'/v procedure (Eq. 9-10) to: one full K-step PGD generation of x'
    against f_w (v=0 throughout, per "v is 0 for the first iteration"),
    then a single one-step weight-ascent jump straight to the gamma*||w_l||
    boundary. A single combined descent step follows, then explicitly
    returns to the unperturbed center (their Eq. 11: w <- (w+v) - eta*grad
    - v, "come back to the center point again for the next start"). No
    clean-loss mixing at all -- unlike DualSAM, this trains purely on the
    adversarial loss.
    """
    model.train()
    alpha = eps * 2.5 / pgd_steps
    tot_loss, correct, n = 0.0, 0, 0

    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)

        # Input perturbation: PGD against the currently weight-perturbed model f_{w+v}
        # (v=0 at the start of every batch -- the weight perturbation below is
        # transient, applied then subtracted back within the same batch, never
        # carried across batches, matching Wu et al.'s "one-step for v is
        # enough" default and their explicit "return to center" step.)
        model.eval()
        adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(pgd_steps):
            adv.requires_grad_(True)
            criterion(model(adv), lbls).backward()
            with torch.no_grad():
                adv = (imgs + torch.clamp(
                    adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()
        model.train()

        # Weight perturbation: one ascent step per parameter tensor ("layer"),
        # taken directly to the gamma*||w_l||-radius boundary in the gradient
        # direction (their Eq. 8-10; with v starting at 0 and one step being
        # sufficient per the paper, this is the one-step realisation of their
        # projected-ascent update, using each tensor's own whole-tensor norm
        # -- not a per-output-channel renorm, which would be a different,
        # stricter constraint than Eq. 8's single per-layer norm bound).
        _bn_freeze(model)
        optimizer.zero_grad()
        out  = model(adv)
        loss = criterion(out, lbls)
        loss.backward()
        v = {}
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is None:
                    continue
                v[p] = (gamma * p.norm()) * p.grad / (p.grad.norm() + 1e-12)
                p.add_(v[p])
        _bn_unfreeze(model)

        # Model training: descend at f_{w+v} on the same adversarial batch,
        # then return to center (Eq. 11): w <- (w+v) - eta*grad - v
        optimizer.zero_grad()
        out  = model(adv)
        loss = criterion(out, lbls)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is None:
                    continue
                p.sub_(v[p])   # undo the weight perturbation before the base optimizer's step
        optimizer.step()

        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_at(model, loader, optimizer, criterion, scheduler, device,
             eps, pgd_steps=10):
    """PGD Adversarial Training (Madry et al., ICLR 2018).

    Random start + K-step L∞ PGD inner loop.
    step size α = ε · 2.5 / K  (standard heuristic).

    PGD runs in model.eval() so BN running statistics are not updated by the
    intermediate attack iterates. model.train() is restored before the
    weight-update step, whose forward pass is on the adversarial batch, so
    BN running statistics are updated with adversarial (not clean) batches.
    Inputs are raw [0,1]; both the random start and each projection step
    are clamped to the valid pixel range (standard PGD convention).
    """
    model.train()
    alpha = eps * 2.5 / pgd_steps
    tot_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)

        # PGD in eval mode — BN uses fixed running stats, not updated by adv examples
        model.eval()
        adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(pgd_steps):
            adv.requires_grad_(True)
            criterion(model(adv), lbls).backward()
            with torch.no_grad():
                adv = (imgs + torch.clamp(
                    adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()
        model.train()

        optimizer.zero_grad()
        out  = model(adv)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.step()

        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_dualsam(model, loader, optimizer, criterion, scheduler, device,
                   eps, pgd_steps=10, beta=0.5, no_ascent=False):
    """DualSAM: ASAM weight ascent + PGD input perturbation, mixed-loss descent.

    Asymmetric steps: ascent on adversarial loss only, descent on mixed TRADES-
    style loss. β is the adversarial weight in the descent loss; adapted each
    epoch by BetaController. (Formerly named train_awp -- renamed since this
    is DualSAM's own method, not Wu et al.'s AWP; see train_awp() below for
    the actual Wu et al. mechanism.)

    no_ascent: skips the weight-space ascent/descent (SAM first_step/
    second_step) entirely and does one plain forward-backward-step on the
    mixed loss via optimizer.base_optimizer instead -- isolates whether the
    mixed loss alone accounts for DualSAM's behaviour, or whether the
    weight-space ascent is doing something beyond it (the ablation arm that
    was previously only reachable via rho=0, which still wasted a redundant
    forward-backward pass on a no-op ascent; this is the direct, efficient
    version of the same arm). No effect on the optimizer object itself --
    the same SAM(...)-wrapped optimizer from run.py is passed in either way,
    this flag just decides whether its ascent machinery is used at all.

    PGD runs in model.eval() to prevent BN stat pollution (same fix as train_at).
    _bn_freeze during the SAM second step prevents further stat pollution at w+ε.
    Inputs are raw [0,1]; PGD is clamped to the valid pixel range throughout.
    """
    model.train()
    alpha = eps * 2.5 / pgd_steps
    tot_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)

        # Step 1: find worst input via PGD in eval mode (BN stats protected)
        model.eval()
        adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(pgd_steps):
            adv.requires_grad_(True)
            criterion(model(adv), lbls).backward()
            with torch.no_grad():
                adv = (imgs + torch.clamp(
                    adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()
        model.train()

        if no_ascent:
            # No weight-space ascent at all: one direct forward-backward-step
            # on the mixed loss, via the plain base optimizer.
            optimizer.zero_grad()
            out  = model(imgs)
            loss = (1 - beta) * criterion(out, lbls) + beta * criterion(model(adv), lbls)
            loss.backward()
            optimizer.base_optimizer.step()
        else:
            # Step 2: first_step ascent on adversarial loss → perturbation targets robust flatness
            optimizer.zero_grad()
            criterion(model(adv), lbls).backward()
            optimizer.first_step(zero_grad=True)   # w → w + ε

            # Step 3: second_step descent on mixed loss (freeze BN stats at perturbed point)
            _bn_freeze(model)
            out  = model(imgs)
            loss = (1 - beta) * criterion(out, lbls) + beta * criterion(model(adv), lbls)
            loss.backward()
            _bn_unfreeze(model)
            optimizer.second_step(zero_grad=True)

        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)
    scheduler.step()
    return tot_loss / n, correct / n


def train_safer_step(model, loader, optimizer, criterion, device, eps,
                     selected_params, pgd_steps=10):
    """SAFER fine-tuning epoch: PGD-AT + SAM restricted to selected_params.

    Per batch:
      1. Generate PGD adversarial example in eval mode (BN stats protected).
      2. Freeze non-selected layers (requires_grad=False).
      3. SAM first_step: ascend on L_adv at current weights.
      4. SAM second_step: descend on L_adv at perturbed weights (same adv sample).
      5. Restore all layers to trainable.
    """
    model.train()
    alpha = eps * 2.5 / pgd_steps
    tot_loss, correct, n = 0, 0, 0

    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)

        # Step 1: PGD in eval mode — BN stats not polluted by adversarial activations
        model.eval()
        adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(pgd_steps):
            adv.requires_grad_(True)
            criterion(model(adv), lbls).backward()
            with torch.no_grad():
                adv = (imgs + torch.clamp(
                    adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()
        model.train()

        # Step 2: freeze non-selected layers
        for name, param in model.named_parameters():
            param.requires_grad_(name in selected_params)

        # Step 3: SAM first_step — ascent on adversarial loss
        optimizer.zero_grad()
        out  = model(adv.detach())
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # Step 4: SAM second_step — descent at w+ε (reuse same adv sample)
        _bn_freeze(model)
        criterion(model(adv.detach()), lbls).backward()
        _bn_unfreeze(model)
        optimizer.second_step(zero_grad=True)

        # Step 5: restore all layers
        for param in model.parameters():
            param.requires_grad_(True)

        tot_loss += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == lbls).sum().item()
        n        += imgs.size(0)

    return tot_loss / n, correct / n


def train_trades(model, loader, optimizer, criterion, scheduler, device,
                 eps, pgd_steps=7, beta=6.0):
    """TRADES (Zhang et al., ICML 2019), Algorithm 1, as implemented in the
    authors' official code (yaodongyu/TRADES, trades.py::trades_loss).

    The paper writes both terms with a generic calibrated loss L (cross-
    entropy); the official code uses the KL divergence for the second term,
    KL(f(x) || f(x')) = CE(f(x), f(x')) - H(f(x)); we follow the code.

    Inner maximisation (model.eval(), as in the official code): start at
    x' = x + 0.001 * N(0, I) (Alg. 1, step 7), then K sign-gradient steps on
    KL(f(x) || f(x')), each projected onto the L-inf eps-ball around x and
    clamped to [0, 1]. No label is used.
    Outer minimisation (model.train()):
        CE(f(x), y) + beta * KL(f(x) || f(x')),   beta = 1/lambda,
    KL summed over classes and averaged over the batch, gradient through both
    f(x) and f(x'); f(x) is computed twice as in the official code (once for
    CE, once as the KL target), which only affects BatchNorm running stats.

    Deviations, both from the shared protocol: K = pgd_steps (7) with step
    2.5 * eps / K (official CIFAR setting: K = 10, step 0.007 at eps = 0.031),
    and eps in raw [0, 1] pixel space like every other method.

    Numerical fix: the KL target is passed as
    log-probabilities (log_target=True) instead of probabilities. Same loss and
    same gradient wherever the official code is finite; the official form gives
    a NaN gradient as soon as one clean softmax probability underflows to 0 in
    float32 (autograd computes log(0) * 0 for the target's gradient; the true
    value is 0). Observed in epoch 1 of BloodMNIST ResNet-18 (3/3 repeats).
    """
    import torch.nn.functional as F
    kl = nn.KLDivLoss(reduction="sum", log_target=True)
    alpha = eps * 2.5 / pgd_steps
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)
        bs = imgs.size(0)

        # inner maximisation in eval mode: BN running stats untouched
        model.eval()
        with torch.no_grad():
            logp_nat = F.log_softmax(model(imgs), dim=1)
        adv = (imgs + 0.001 * torch.randn_like(imgs)).detach()
        for _ in range(pgd_steps):
            adv.requires_grad_(True)
            loss_kl = kl(F.log_softmax(model(adv), dim=1), logp_nat)
            grad = torch.autograd.grad(loss_kl, [adv])[0]
            with torch.no_grad():
                adv = adv + alpha * grad.sign()
                adv = torch.min(torch.max(adv, imgs - eps), imgs + eps).clamp(0, 1)
            adv = adv.detach()
        model.train()

        # outer minimisation
        optimizer.zero_grad()
        logits_nat = model(imgs)
        loss_nat = F.cross_entropy(logits_nat, lbls)
        loss_rob = kl(F.log_softmax(model(adv), dim=1),
                      F.log_softmax(model(imgs), dim=1)) / bs
        loss = loss_nat + beta * loss_rob
        loss.backward()
        optimizer.step()

        tot_loss += loss.item() * bs
        correct  += (logits_nat.argmax(1) == lbls).sum().item()
        n        += bs
    scheduler.step()
    return tot_loss / n, correct / n
