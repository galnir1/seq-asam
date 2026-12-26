import torch


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (Foret et al., 2021).

    Each training step requires two forward-backward passes:

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.first_step(zero_grad=True)   # climb to w + e(w)

        loss2 = criterion(model(x), y)
        loss2.backward()
        optimizer.second_step(zero_grad=True)  # descent at perturbed point

    Args:
        params: model parameters.
        base_optimizer: SGD or Adam class (not instance).
        rho: perturbation radius. 0.05 (default, clean data), 0.1–0.2
             recommended for noisy/corrupted data.
        adaptive: if True, uses ASAM (element-wise weight-scaled
                  perturbation). More robust to weight magnitude variation.
        **kwargs: forwarded to base_optimizer (lr, momentum, weight_decay…).
    """

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "SAM requires a closure"
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


class CSAM(SAM):
    """Consensus-SAM (C-SAM).

    Averages gradients across K augmented views of the batch before the
    perturbation step.  The averaged gradient approximates

        ∇_w E_ξ [ L(w, x + ξ) ]

    — the gradient of the *expected* noisy loss — so the perturbation
    points toward the worst-case direction that is consistently bad
    across the entire noise distribution, not just one realization.

    Training loop (the only difference from SAM is the first step):

        enable_running_stats(model)
        optimizer.zero_grad()
        for k in range(optimizer.K):
            out_k = model(consensus_noise(images))   # different noise each time
            loss_k = criterion(out_k, labels)
            if k == 0: outputs, loss = out_k, loss_k  # save for metrics
            (loss_k / optimizer.K).backward()          # accumulate 1/K each time

        optimizer.first_step(zero_grad=True)           # uses averaged gradient

        disable_running_stats(model)
        criterion(model(images), labels).backward()    # second pass: clean batch
        optimizer.second_step(zero_grad=True)

    Args:
        K: number of noisy views to average over (2–4 is sufficient).
    """

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, K=3, **kwargs):
        super().__init__(params, base_optimizer, rho=rho, adaptive=adaptive, **kwargs)
        self.K = K


class GSAM(SAM):
    """Surrogate Gap Guided SAM (Zhuang et al., ICLR 2022, arXiv:2203.08065),
    Algorithm 1, matching the official code (juntang-zhuang/GSAM,
    gsam.py::gradient_decompose).

    Steps 1-2 are SAM's: ascend to w+e with e = rho*g/||g||, take the
    perturbed gradient g_p there. Step 3 decomposes the CLEAN gradient g into
    parts parallel and orthogonal to g_p, using one global inner product over
    all parameters: g_perp = g - cos(g, g_p) * ||g||/||g_p|| * g_p.
    Step 4 descends along g_p - alpha*g_perp: SAM's step plus an ascent along
    g_perp, which leaves the perturbed loss unchanged while shrinking the
    surrogate gap h = L_p - L.

    Deliberate deviation (shared protocol of the comparison): rho is held
    constant instead of the paper's rho_t schedule that decays with the lr.
    """

    def __init__(self, params, base_optimizer, rho=0.05, alpha=0.1,
                 adaptive=False, **kwargs):
        super().__init__(params, base_optimizer, rho=rho, adaptive=adaptive, **kwargs)
        self.alpha = alpha

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["clean_grad"] = p.grad.clone()
        super().first_step(zero_grad=zero_grad)

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        pairs = [(p, self.state[p]["clean_grad"])
                 for group in self.param_groups for p in group["params"]
                 if p.grad is not None and "clean_grad" in self.state[p]]
        inner = sum((g * p.grad).sum() for p, g in pairs)
        g_norm = torch.sqrt(sum((g * g).sum() for _, g in pairs))
        gp_norm = torch.sqrt(sum((p.grad * p.grad).sum() for p, _ in pairs))
        cosine = inner / (g_norm * gp_norm + 1e-12)
        for p, g in pairs:
            g_perp = g - cosine * g_norm * p.grad / (gp_norm + 1e-12)
            p.grad.add_(g_perp, alpha=-self.alpha)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and "old_p" in self.state[p]:
                    p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()


class WSAM(SAM):
    """Weighted SAM (Yue, Jiang, Ye, Gao, Liu & Zhang, KDD 2023,
    "Sharpness-aware minimization revisited: Weighted sharpness as a
    regularization term," 2023, arXiv:2305.15817).

    Blends the clean loss and SAM's perturbed loss rather than modifying the
    perturbation geometry:

        L^WSAM(w) = (1-2*gamma)/(1-gamma) * L(w) + gamma/(1-gamma) * L^SAM(w)

    gamma in [0,1): gamma=0 reduces to the vanilla loss, gamma=0.5 reduces to
    plain SAM, gamma>0.5 weights sharpness more heavily than SAM does.

    The ascent step (first_step) is unmodified plain SAM ascent. second_step
    blends the clean gradient (cached from first_step, before ascending) with
    the perturbed-point gradient before the descent step, instead of using
    the perturbed-point gradient alone the way plain SAM does.

    gamma: blend weight (default 0.8, this codebase's convention; Yue et al.
           report 0.8 as their own best setting on several benchmarks).
    decoupled: False (default) = Coupled-WSAM, Yue et al. Algorithm 4: the
           whole blended gradient c1*g_clean + c2*g_perturbed goes through
           the base optimizer, so SGD momentum also accumulates the
           sharpness term. This is what every main-sweep WSAM run used.
           True = WSAM as in Yue et al. Algorithm 2 ("weight decouple"): the
           base optimizer (momentum, weight decay) sees only the clean
           gradient, and the sharpness term c2*(g_perturbed - g_clean) is
           applied once, scaled by the current learning rate, outside the
           momentum: w <- w - lr*(m_clean + c2*(g_perturbed - g_clean)).
    """

    def __init__(self, params, base_optimizer, rho=0.05, gamma=0.8,
                 adaptive=False, decoupled=False, **kwargs):
        super().__init__(params, base_optimizer, rho=rho, adaptive=adaptive, **kwargs)
        assert 0.0 <= gamma < 1.0, f"Invalid gamma, must be in [0,1): {gamma}"
        self.gamma = gamma
        self.decoupled = decoupled

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["clean_grad"] = p.grad.clone()
        super().first_step(zero_grad=zero_grad)

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        c1 = (1.0 - 2.0 * self.gamma) / (1.0 - self.gamma)
        c2 = self.gamma / (1.0 - self.gamma)
        if self.decoupled:
            self._second_step_decoupled(c2)
        else:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None or "old_p" not in self.state[p]:
                        continue
                    if "clean_grad" in self.state[p]:
                        p.grad.data = c1 * self.state[p]["clean_grad"] + c2 * p.grad.data
                    p.data = self.state[p]["old_p"]
            self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def _second_step_decoupled(self, c2):
        # Yue et al. Algorithm 2, line 7: the base optimizer steps on the clean
        # gradient only; the sharpness term is added afterwards at the same
        # learning rate, without entering the momentum buffer.
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "old_p" not in self.state[p]:
                    continue
                if "clean_grad" in self.state[p]:
                    g_clean = self.state[p]["clean_grad"]
                    self.state[p]["sharp_term"] = p.grad.data - g_clean
                    p.grad.data = g_clean.clone()
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                sharp = self.state[p].pop("sharp_term", None)
                if sharp is not None:
                    p.data.add_(sharp, alpha=-lr * c2)


class CRSAM(SAM):
    """Curvature Regularized SAM (Wu, Luo & Wunsch, AAAI 2024).

    Real mechanism (their Eq. 6-7), not a hand-derived gradient nudge:

        L^CR-SAM(w) = L^SAM(w) + R_c(w)
        R_c(w) = alpha*log(L(w+rho*v)+L(w-rho*v)-2L(w))
               + beta*log(L(w+rho*v)-L(w-rho*v))

    where v is the (detached) normalised gradient direction -- the same
    direction SAM's own ascent already uses, so w+rho*v is exactly SAM's
    perturbed point and L(w+rho*v) is exactly L^SAM(w). w-rho*v is a NEW
    third evaluation point this method needs that plain SAM never visits.

    Because this needs three forward passes (w, w+rho*v, w-rho*v) composed
    into one differentiable scalar before a single combined backward, it
    cannot reuse the shared two-pass train_sam() loop the way SAM/ASAM/GSAM/
    WSAM do -- see train.py::train_crsam(), which calls first_step() to
    ascend (reusing plain SAM's ascent/direction logic), then neg_step() to
    jump to the mirrored point, then restore() before composing R_c(w) and
    calling .backward() once, then second_step() to apply the already-
    populated gradient.

    alpha, beta: regulariser weights (paper's own settings: alpha=0.10,
    beta=0.01 for CNNs; alpha=0.05, beta=0.01 for ViTs).
    """

    def __init__(self, params, base_optimizer, rho=0.05, alpha=0.1, beta=0.01,
                 adaptive=False, **kwargs):
        super().__init__(params, base_optimizer, rho=rho, adaptive=adaptive, **kwargs)
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        super().first_step(zero_grad=zero_grad)
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    self.state[p]["e_w"] = p.data - self.state[p]["old_p"]

    @torch.no_grad()
    def neg_step(self):
        """Jump from w+rho*v (current position) to w-rho*v."""
        for group in self.param_groups:
            for p in group["params"]:
                s = self.state[p]
                if "old_p" in s and "e_w" in s:
                    p.data = s["old_p"] - s["e_w"]

    @torch.no_grad()
    def restore(self):
        """Return to the original point w."""
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.data = self.state[p]["old_p"]

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        # p is already restored to w and p.grad already holds the combined
        # gradient of L^SAM(w)+R_c(w) (populated externally by
        # train_crsam()'s single backward() call over the composed loss).
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
