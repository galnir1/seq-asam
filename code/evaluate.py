"""
evaluate.py — Clean and adversarial evaluation.

evaluate()        → loss, accuracy, all labels, all predictions, softmax probs
evaluate_robust() → adversarial/corruption accuracy + per-sample predictions
compute_metrics() → balanced accuracy, macro-F1, per-class report
evaluate_autoattack() → AutoAttack (Croce & Hein, 2020) robust accuracy

Running this file evaluates one saved checkpoint with AutoAttack:
    python -m code.evaluate --dataset bloodmnist --model resnet18 --method seq --seed 42
"""

import torch
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, classification_report
import torchvision.transforms.functional as TF


def evaluate(model, loader, criterion, device):
    """Clean evaluation. Returns (loss, acc, y_true, y_pred, y_prob)."""
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs  = imgs.to(device)
            lbls  = lbls.squeeze(1).long().to(device)
            out   = model(imgs)
            loss  = criterion(out, lbls)
            preds = out.argmax(1)
            tot_loss += loss.item() * imgs.size(0)
            correct  += (preds == lbls).sum().item()
            n        += imgs.size(0)
            all_labels.extend(lbls.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(torch.softmax(out, dim=1).cpu().numpy())
    return (tot_loss / n, correct / n,
            np.array(all_labels), np.array(all_preds),
            np.array(all_probs, dtype=np.float32))


def evaluate_robust(model, loader, criterion, device, eps=None, norm="linf", steps=10):
    """Accuracy and per-sample predictions under adversarial attacks or corruptions.

    Returns (accuracy: float, y_pred: np.ndarray[int]).

    Adversarial attacks (require eps):
      norm="fgsm"          — single-step L∞
      norm="linf"          — K-step PGD L∞, ε=eps
      norm="l2"            — K-step PGD L2, ε=eps

    Medical-imaging corruptions (eps unused):
      norm="gaussian_noise" — additive N(0, 0.08²) noise
      norm="salt_pepper"    — impulse noise, 5% corrupted pixels
      norm="gaussian_blur"  — Gaussian blur σ=1.0 (5×5 kernel)

    Notes:
      - model.eval() is set internally; BN uses fixed running stats for the attack.
      - Inputs are raw [0,1] (normalisation happens inside the model, see
        models.py::_NormalizeWrapper); every attack/corruption below clamps
        to [0,1] to stay in the valid pixel range, in addition to the L∞/L2
        ball projection that enforces the attack budget itself.
    """
    model.eval()
    correct, n = 0, 0
    all_preds  = []

    if norm in ("linf", "l2", "fgsm"):
        alpha = eps * 2.5 / steps

    for imgs, lbls in loader:
        imgs = imgs.to(device)
        lbls = lbls.squeeze(1).long().to(device)

        if norm == "fgsm":
            adv = imgs.clone().detach().requires_grad_(True)
            criterion(model(adv), lbls).backward()
            adv = (imgs + eps * adv.grad.sign()).clamp(0, 1).detach()

        elif norm == "linf":
            adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
            for _ in range(steps):
                adv.requires_grad_(True)
                criterion(model(adv), lbls).backward()
                with torch.no_grad():
                    adv = (imgs + torch.clamp(
                        adv + alpha * adv.grad.sign() - imgs, -eps, eps)).clamp(0, 1).detach()

        elif norm == "l2":
            adv = (imgs + torch.empty_like(imgs).uniform_(-eps, eps)).clamp(0, 1).detach()
            for _ in range(steps):
                adv.requires_grad_(True)
                criterion(model(adv), lbls).backward()
                with torch.no_grad():
                    grad      = adv.grad
                    grad_norm = grad.view(grad.size(0), -1).norm(2, dim=1)
                    grad_norm = grad_norm.view(-1, 1, 1, 1).clamp(min=1e-12)
                    adv       = adv + alpha * grad / grad_norm
                    delta     = adv - imgs
                    delta     = delta * (eps / delta.view(
                        delta.size(0), -1).norm(2, dim=1).clamp(min=eps)
                        .view(-1, 1, 1, 1))
                    adv = (imgs + delta).clamp(0, 1).detach()

        elif norm == "gaussian_noise":
            adv = (imgs + 0.08 * torch.randn_like(imgs)).clamp(0, 1).detach()

        elif norm == "salt_pepper":
            # Raw [0,1] pixel space: salt = white (1.0), pepper = black (0.0) --
            # the standard definition, not a per-image min/max workaround
            # (which was only needed when inputs were in normalised space).
            noise  = torch.rand_like(imgs)
            salt   = (noise < 0.025).float()
            pepper = (noise > 0.975).float()
            adv    = (imgs * (1 - salt - pepper) + salt * 1.0 + pepper * 0.0).detach()

        elif norm == "gaussian_blur":
            adv = TF.gaussian_blur(imgs, kernel_size=5, sigma=1.0).clamp(0, 1).detach()

        else:
            raise ValueError(f"Unknown norm '{norm}'.")

        with torch.no_grad():
            preds = model(adv).argmax(1)
        correct   += (preds == lbls).sum().item()
        n         += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())

    return correct / n, np.array(all_preds, dtype=np.int64)


def compute_metrics(labels, preds, class_names):
    """Return dict of balanced_acc, macro_f1, per_class report."""
    bal_acc  = balanced_accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    per_class = classification_report(
        labels, preds, target_names=class_names,
        output_dict=True, zero_division=0)
    return dict(balanced_acc=bal_acc, macro_f1=macro_f1, per_class=per_class)


# ---------------------------------------------------------------------------
# AutoAttack 
# ---------------------------------------------------------------------------

def evaluate_autoattack(model, x, y, device, eps, n_classes, version="standard",
                        attacks=None, bs=200, log_path=None, seed=0):
    """AutoAttack (Croce & Hein, ICML 2020; github.com/fra31/auto-attack), L-inf.

    x: raw [0,1] images (CPU tensor), y: labels. The model normalises
    internally, so AutoAttack's [0,1] box is the same pixel space as training.

    Differences from the AutoAttack defaults:
      * targeted attacks (APGD-T, FAB-T) use min(9, C-1) target classes; the
        default 9 assumes >= 10 classes (BloodMNIST has 8, PathMNIST 9), and
        AutoAttack only warns about it;
      * a fixed seed, so a rerun repeats the same attack.

    Returns (robust_acc, info, x_adv). robust_acc is recomputed on x_adv after
    the attack; info holds the clean accuracy and the robust accuracy and
    cumulative time after each component, parsed from AutoAttack's log.
    """
    import re
    import time
    from autoattack import AutoAttack     # imported here: only this function needs it

    model.eval()

    class _EmptyBatchSafe(torch.nn.Module):
        # Square calls the model on an empty batch when no image is left to attack
        # (e.g. NaN-diverged weights: every margin is NaN). timm's Twins cannot reshape
        # an empty batch, so answer it without running the model. Non-empty batches
        # go straight to the model, so every other result is unchanged.
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, inp):
            if inp.shape[0] == 0:
                return inp.new_zeros((0, n_classes))
            return self.m(inp)

    net = _EmptyBatchSafe(model).eval()
    kw = dict(norm="Linf", eps=eps, seed=seed, device=device,
              log_path=None if log_path is None else str(log_path))
    if version == "standard":
        adversary = AutoAttack(net, version="standard", **kw)
    else:
        adversary = AutoAttack(net, version="custom", attacks_to_run=list(attacks), **kw)
    n_tgt = min(9, n_classes - 1)
    adversary.apgd_targeted.n_target_classes = n_tgt
    adversary.fab.n_target_classes = n_tgt

    t0 = time.time()
    x_adv = adversary.run_standard_evaluation(x, y, bs=bs)
    total = time.time() - t0

    correct = 0
    with torch.no_grad():
        for i in range(0, len(y), bs):
            xb, xa = x[i:i + bs].to(device), x_adv[i:i + bs].to(device)
            assert (xa - xb).abs().max().item() <= eps + 1e-5, "perturbation outside the eps-ball"
            assert xa.min().item() >= 0 and xa.max().item() <= 1, "image outside [0,1]"
            correct += (model(xa).argmax(1).cpu() == y[i:i + bs]).sum().item()
    robust_acc = correct / len(y)

    info = dict(attacks=list(adversary.attacks_to_run), n_target_classes=n_tgt,
                time_total_s=round(total, 1))
    if log_path is not None:
        log = open(log_path).read()
        m = re.search(r"initial accuracy: ([\d.]+)%", log)
        if m:
            info["clean_acc"] = float(m.group(1)) / 100
        for att, acc, sec in re.findall(
                r"robust accuracy after (\S+): ([\d.]+)% \(total time ([\d.]+) s\)", log):
            info[f"acc_after_{att.lower()}"] = float(acc) / 100
            info[f"time_{att.lower()}"] = float(sec)      # cumulative since the start
    return robust_acc, info, x_adv


def _autoattack_cli():
    """Evaluate one saved checkpoint of the paper with AutoAttack and append a
    row to results/autoattack/{dataset}_aa.csv. Checkpoints are found as in
    scripts/paper_figures.ipynb: seed 42 in results/, other seeds in
    results/multiseed/, DAT in results/dat/. PGD-10 accuracy on the same images
    is read from the run's predictions.npz (the paper's own evaluation).
    TRADES checkpoints are in results/trades/, AT + warmup in results/at_warmup/,
    and --size != 28 in results/{dataset}{size}/, written to
    {dataset}_{size}_aa.csv so they never mix with the 28x28 rows."""
    import argparse
    import csv
    from pathlib import Path
    from code.config import DATASET_INFO, SHARED_EPS
    from code.datasets import get_loaders
    from code.models import build_model

    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=_autoattack_cli.__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, help="seq | at | dat | safer")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n_ex", type=int, default=0, help="first N test images (0 = all)")
    p.add_argument("--version", default="standard", help="standard | custom")
    p.add_argument("--attacks", default="apgd-ce,apgd-t,fab-t,square",
                   help="components, used with --version custom")
    p.add_argument("--bs", type=int, default=0)
    p.add_argument("--out_dir", default="results/autoattack")
    p.add_argument("--size", type=int, default=28,
                   help="MedMNIST+ image size of the checkpoint (28; 224 = higher-resolution check)")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASET_INFO[a.dataset]
    n_cls = len(cfg["class_names"])

    if a.size != 28:                                       # BloodMNIST-224 check
        base = root / "results" / f"{a.dataset}{a.size}"
    elif a.method == "trades":                             # TRADES, all seeds
        base = root / "results" / "trades"
    elif a.method == "at-warmup":                          # AT + warmup, all seeds
        base = root / "results" / "at_warmup"
    elif a.method in ("seq-p1sgd", "seq-norestart", "seq-noramp"):
        base = root / "results" / "ablation_components"
    elif a.method.startswith("seq-"):                      # seq-S{n}, seq-eps{n}
        base = root / "results" / "ablation_seq"
    elif a.method == "dat":
        base = root / "results" / "dat"
    elif a.seed == 42 and a.method == "wsam-decoupled":   # seed-42 WSAM of the paper
        base = root / "results" / "wsam_decoupled"
    elif a.seed == 42:
        base = root / "results"
    else:
        base = root / "results" / "multiseed"
    runs = [d for d in sorted(base.glob(f"{a.dataset}_{a.model}_{a.method}_lr*_seed{a.seed}"))
            if (d / "best_model.pth").exists()]
    if len(runs) != 1:
        raise SystemExit(f"expected exactly one run folder, found {len(runs)}: {runs}")
    run_dir = runs[0]

    mean, std = cfg["mean"], cfg["std"]
    if cfg["grayscale"]:
        mean, std = mean * 3, std * 3
    model = build_model(a.model, n_cls, device, mean, std)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device))
    model.eval()

    _, _, test_loader, _, _, _ = get_loaders(a.dataset, 256, size=a.size)  # shuffle=False
    xs, ys = zip(*[(x, y.squeeze(1).long()) for x, y in test_loader])
    x_test, y_test = torch.cat(xs), torch.cat(ys)
    n = len(y_test) if a.n_ex <= 0 else min(a.n_ex, len(y_test))
    x_test, y_test = x_test[:n], y_test[:n]

    pred = np.load(run_dir / "predictions.npz")
    assert (pred["y_true"][:n] == y_test.numpy()).all(), "test order differs from predictions.npz"
    pgd10_acc = float((pred["y_pred_linf"][:n] == pred["y_true"][:n]).mean())

    out_root = root / a.out_dir
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    sz = "" if a.size == 28 else f"_{a.size}"
    tag = f"{a.dataset}{sz}_{a.model}_{a.method}_seed{a.seed}_n{n}_{a.version}"
    log_path = out_root / "logs" / f"{tag}.log"
    if log_path.exists():
        log_path.unlink()
    bs = a.bs or ({"resnet18": 500}.get(a.model, 200) if a.size == 28 else 100)
    print(f"{tag}: {n} images, {n_cls} classes, bs {bs}, ckpt {run_dir.name}", flush=True)

    aa_acc, info, _ = evaluate_autoattack(
        model, x_test, y_test, device, SHARED_EPS, n_cls, version=a.version,
        attacks=a.attacks.split(","), bs=bs, log_path=log_path)

    fields = ["dataset", "model", "method", "seed", "n_ex", "version", "attacks",
              "n_target_classes", "clean_acc", "pgd10_acc", "aa_acc",
              "acc_after_apgd-ce", "acc_after_apgd-t", "acc_after_fab-t", "acc_after_square",
              "time_apgd-ce", "time_apgd-t", "time_fab-t", "time_square",
              "time_total_s", "gpu", "ckpt"]
    row = dict(info, dataset=a.dataset, model=a.model, method=a.method, seed=a.seed,
               n_ex=n, version=a.version, attacks=" ".join(info["attacks"]),
               pgd10_acc=pgd10_acc, aa_acc=aa_acc, ckpt=str(run_dir.relative_to(root)),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    csv_path = out_root / f"{a.dataset}{sz}_aa.csv"       # 224 -> bloodmnist_224_aa.csv
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)

    flag = "" if aa_acc <= pgd10_acc + 1e-9 else "   <-- AA above PGD-10, check!"
    print(f"\n{tag}: clean {info.get('clean_acc', float('nan')):.4f} | PGD-10 {pgd10_acc:.4f} "
          f"| AA {aa_acc:.4f} | {info['time_total_s']/60:.1f} min{flag}\n  -> {csv_path}",
          flush=True)


if __name__ == "__main__":
    _autoattack_cli()
