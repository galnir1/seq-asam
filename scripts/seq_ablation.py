"""
SEQ-ASAM ablations, BloodMNIST, 5 seeds. Standalone runner: the
main code (code/run.py, code/train.py, ...) is NOT modified. This file
reproduces run_one()'s "seq" code path line for line and adds two knobs:

  --switch S      Phase 1 (ASAM, clean) for epochs 1..S, Phase 2 (PGD-AT,
                  fresh SGD + fresh cosine schedule) for epochs S+1..T.
                  run_one() hard-codes S = T // 2 = 25.
  --eps_end E     Final TRAINING budget of the Phase-2 ramp. The ramp keeps
                  SEQ-SAM's shape: eps_t = E * (1/4 + 3/4 * (t-S)/(T-S)),
                  i.e. it starts at E/4 and ends at E. run_one() uses E = 8/255.

Component ablation -- three switches, each turning off one of the
three things SEQ-ASAM adds to DAT. Defaults = SEQ-ASAM:

  --phase1 {asam,sgd}   Phase-1 optimizer. "sgd": plain SGD + momentum on
                        clean images (train_standard), one pass per step.
  --restart {yes,no}    "no": one optimizer and one cosine schedule over all T
                        epochs, as in DAT (with ASAM, Phase 2 keeps stepping
                        ASAM's inner SGD, so its momentum carries over).
  --ramp {yes,no}       "no": constant budget eps_end from epoch S+1 on (PGD
                        random start and step size at their full values).

All three off (sgd, no, no) is DAT; all on is SEQ-ASAM. Runs that use any of
them go to results/ablation_components/ unless --results_dir is given.

Evaluation is exactly the paper's and does NOT depend on --eps_end: FGSM and
PGD-linf at 8/255, PGD-l2 at 128/255 (10 steps), and the three corruptions.

    python scripts/seq_ablation.py --dataset bloodmnist --model resnet18 --seed 42 --switch 10
    python scripts/seq_ablation.py --dataset bloodmnist --model swin --seed 123 --eps_end 16/255

Results: results/ablation_seq/{dataset}_results.csv (same columns as the main
CSVs plus switch / eps_end / eps_start) and one folder per run. The
"optimizer" column holds the ablation label, e.g. "seq-S10" or "seq-eps16",
so the queue can tell which runs are done.
"""
import argparse
import csv
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sam_opt import SAM                                            # noqa: E402
from code.config import (DATASET_INFO, SHARED_EPS, SHARED_LR, SHARED_RHO,  # noqa: E402
                         SHARED_WEIGHT_DECAY)
from code.datasets import get_loaders                              # noqa: E402
from code.models import build_model                                # noqa: E402
from code.train import train_sam, train_at, train_standard         # noqa: E402
from code.evaluate import evaluate, evaluate_robust, compute_metrics  # noqa: E402
from code.plots import plot_curves, plot_confusion                 # noqa: E402
from code.run import set_seed, _CSV_FIELDS                         # noqa: E402
from code.main import get_device                                   # noqa: E402

# same per-architecture batch sizes as code/main.py (MODEL_BATCH_SIZE)
BATCH = {"maxvit": 64, "swin": 128, "vit": 128, "pvt": 128, "twins": 128, "convnext": 128}
EXTRA_FIELDS = ["switch", "eps_end", "eps_start"]
COMPONENT_FIELDS = ["phase1", "restart", "ramp"]   # only in results/ablation_components


def parse_eps(s):
    """'16/255' or '0.0627' -> float."""
    return float(Fraction(s)) if "/" in s else float(s)


def label_for(switch, eps_end, epochs, phase1="asam", restart=True, ramp=True):
    """Ablation label used as the 'optimizer' column and in the run folder name."""
    parts = ["seq"]
    if switch != epochs // 2:
        parts.append(f"S{switch}")
    if abs(eps_end - SHARED_EPS) > 1e-12:
        parts.append(f"eps{round(eps_end * 255)}")
    if phase1 != "asam":
        parts.append(f"p1{phase1}")
    if not restart:
        parts.append("norestart")
    if not ramp:
        parts.append("noramp")
    return "-".join(parts) if len(parts) > 1 else "seq-baseline"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="bloodmnist")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--switch", type=int, default=None, help="Phase-1 length S (default T//2)")
    p.add_argument("--eps_end", type=str, default="8/255", help="final training budget, e.g. 16/255")
    p.add_argument("--phase1", choices=["asam", "sgd"], default="asam")
    p.add_argument("--restart", choices=["yes", "no"], default="yes")
    p.add_argument("--ramp", choices=["yes", "no"], default="yes")
    p.add_argument("--results_dir", default=None,
                   help="default: results/ablation_seq, or results/ablation_components "
                        "when --phase1/--restart/--ramp differ from SEQ-ASAM")
    args = p.parse_args()
    restart, ramp = args.restart == "yes", args.ramp == "yes"
    component_run = args.phase1 != "asam" or not restart or not ramp
    if args.results_dir is None:
        args.results_dir = ("results/ablation_components" if component_run
                            else "results/ablation_seq")

    T = args.epochs
    S = args.switch if args.switch is not None else T // 2
    if not 1 <= S < T:
        sys.exit(f"--switch must be in [1, {T - 1}], got {S}")
    eps_end = parse_eps(args.eps_end)
    eps_eval = SHARED_EPS                     # evaluation budget is fixed: 8/255
    lr, rho, wd = SHARED_LR, SHARED_RHO, SHARED_WEIGHT_DECAY
    pgd_steps = 7
    device = get_device()

    ds, model_name, seed = args.dataset, args.model, args.seed
    ds_cfg = DATASET_INFO[ds]
    class_names = ds_cfg["class_names"]
    num_classes = len(class_names)

    # as in code/main.py: loaders are built before run_one() seeds everything
    bs = BATCH.get(model_name, 256)
    train_loader, val_loader, test_loader, _, _, _ = get_loaders(ds, bs)

    # ---- from here on: run_one(opt_name="seq", ...) with S and eps_end exposed ----
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    abl = label_for(S, eps_end, T, args.phase1, restart, ramp)
    run_name = f"{ds}_{model_name}_{abl}_lr{lr}_rho{rho}_ep{T}_seed{seed}"
    out_root = ROOT / args.results_dir
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    mean, std = ds_cfg["mean"], ds_cfg["std"]
    if ds_cfg["grayscale"]:
        mean, std = mean * 3, std * 3
    model = build_model(model_name, num_classes, device, mean, std)
    criterion = nn.CrossEntropyLoss()

    # Phase-1 optimizer: ASAM (SEQ-ASAM) or plain SGD + momentum (--phase1 sgd)
    if args.phase1 == "asam":
        p1_opt = SAM(model.parameters(), torch.optim.SGD, rho=rho, adaptive=True,
                     lr=lr, momentum=0.9, weight_decay=wd)
        p1_base = p1_opt.base_optimizer
    else:
        p1_opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        p1_base = p1_opt
    if restart:
        # SEQ-ASAM: fresh SGD + fresh cosine schedule for Phase 2
        p1_sched = CosineAnnealingLR(p1_base, T_max=S, eta_min=1e-5)
        p2_opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        p2_sched = CosineAnnealingLR(p2_opt, T_max=T - S, eta_min=1e-5)
    else:
        # --restart no (as DAT): one optimizer and one cosine schedule over all T
        # epochs; Phase 2 keeps stepping Phase 1's (inner) SGD and its momentum
        p1_sched = CosineAnnealingLR(p1_base, T_max=T, eta_min=1e-5)
        p2_opt, p2_sched = p1_base, p1_sched
    eps_start = eps_end / 4 if ramp else eps_end

    history = dict(run_name=run_name, optimizer=abl, model=model_name, dataset=ds,
                   lr=lr, rho=rho, epochs=T, seed=seed,
                   train_loss=[], val_loss=[], train_acc=[], val_acc=[], epoch_times=[],
                   train_eps=[])
    best_val_acc = 0.0
    last_ckpt = out_dir / "best_model.pth"
    run_start = time.time()

    print(f"\n{'─'*64}\n  {ds.upper()} | {model_name.upper()} | {abl.upper()} | "
          f"S={S} eps_end={eps_end*255:.2f}/255 | epochs={T} seed={seed}\n{'─'*64}")

    for epoch in range(1, T + 1):
        t0 = time.time()
        if epoch <= S:
            if args.phase1 == "asam":
                tr_loss, tr_acc = train_sam(model, train_loader, p1_opt, criterion,
                                            p1_sched, device)
            else:
                tr_loss, tr_acc = train_standard(model, train_loader, p1_opt, criterion,
                                                 p1_sched, device)
            cur_eps = 0.0
        else:
            if epoch == S + 1:
                model.load_state_dict(torch.load(last_ckpt, map_location=device))
                print(f"  [SEQ] Phase 1→2 at epoch {S}: restored Phase 1's final model "
                      f"(val={best_val_acc:.3f})")
            if ramp:
                progress = (epoch - S) / (T - S)
                cur_eps = eps_end * (0.25 + 0.75 * progress)
            else:
                cur_eps = eps_end              # --ramp no: full budget from epoch S+1
            tr_loss, tr_acc = train_at(model, train_loader, p2_opt, criterion,
                                       p2_sched, device, eps=cur_eps, pgd_steps=pgd_steps)

        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        for k, v in [("train_loss", tr_loss), ("val_loss", val_loss), ("train_acc", tr_acc),
                     ("val_acc", val_acc), ("train_eps", cur_eps)]:
            history[k].append(v)
        if epoch == T or epoch == S:
            torch.save(model.state_dict(), last_ckpt)
        best_val_acc = max(best_val_acc, val_acc)
        et = time.time() - t0
        history["epoch_times"].append(et)
        print(f"  ep {epoch:3d}/{T} | tr {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {val_loss:.4f}/{val_acc:.3f} | eps {cur_eps*255:5.2f}/255 | {et:.1f}s")

    train_time_total = sum(history["epoch_times"])

    # ---- evaluation: identical to run_one(), always at the paper's budgets ----
    test_start = time.time()
    model.load_state_dict(torch.load(last_ckpt, map_location=device))
    test_loss, test_acc, test_labels, test_preds, test_probs = evaluate(
        model, test_loader, criterion, device)
    metrics = compute_metrics(test_labels, test_preds, class_names)
    cm = confusion_matrix(test_labels, test_preds)

    eps_l2 = 128 / 255
    rob_fgsm, p_fgsm = evaluate_robust(model, test_loader, criterion, device, eps=eps_eval, norm="fgsm")
    rob_linf, p_linf = evaluate_robust(model, test_loader, criterion, device, eps=eps_eval,
                                       norm="linf", steps=10)
    rob_l2, p_l2 = evaluate_robust(model, test_loader, criterion, device, eps=eps_l2,
                                   norm="l2", steps=10)
    avg_rob = (rob_fgsm + rob_linf + rob_l2) / 3
    c_gn, p_gn = evaluate_robust(model, test_loader, criterion, device, norm="gaussian_noise")
    c_sp, p_sp = evaluate_robust(model, test_loader, criterion, device, norm="salt_pepper")
    c_bl, p_bl = evaluate_robust(model, test_loader, criterion, device, norm="gaussian_blur")
    avg_corr = (c_gn + c_sp + c_bl) / 3
    test_time = time.time() - test_start

    np.savez_compressed(out_dir / "predictions.npz", y_true=test_labels, y_prob=test_probs,
                        y_pred_clean=test_preds, y_pred_fgsm=p_fgsm, y_pred_linf=p_linf,
                        y_pred_l2=p_l2, y_pred_gnoise=p_gn, y_pred_sp=p_sp, y_pred_blur=p_bl)

    history.update(dict(
        hyperparameters=dict(opt_name="seq", ablation=abl, model_name=model_name, dataset=ds,
                             lr=lr, rho=rho, epochs=T, weight_decay=wd, seed=seed,
                             batch_size=bs, pgd_steps=pgd_steps, seq_switch=S,
                             eps_end=eps_end, eps_start=eps_start, eps_eval=eps_eval,
                             phase1=args.phase1, restart=restart, ramp=ramp),
        switch=S, eps_end=eps_end, eps_start=eps_start,
        phase1=args.phase1, restart=args.restart, ramp=args.ramp,
        train_time_total=train_time_total, test_time=test_time,
        total_run_time=time.time() - run_start,
        test_loss=test_loss, test_acc=test_acc, balanced_acc=metrics["balanced_acc"],
        macro_f1=metrics["macro_f1"], per_class=metrics["per_class"], best_val_acc=best_val_acc,
        rob_fgsm=rob_fgsm, rob_linf=rob_linf, rob_l2=rob_l2, avg_rob=avg_rob,
        corr_gnoise=c_gn, corr_sp=c_sp, corr_blur=c_bl, avg_corr=avg_corr))
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    csv_path = out_root / f"{ds}_results.csv"
    fields = _CSV_FIELDS + EXTRA_FIELDS + (COMPONENT_FIELDS if component_run else [])
    new = not csv_path.exists()
    if not new:   # append in the existing file's own column order
        with open(csv_path, newline="") as f:
            fields = next(csv.reader(f))
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: history.get(k, float("nan")) for k in fields})

    plot_curves(history, out_dir / "curves.png")
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png", run_name)
    print(f"\n  clean {test_acc:.3f} | FGSM {rob_fgsm:.3f} | PGD-linf {rob_linf:.3f} | "
          f"PGD-l2 {rob_l2:.3f} | AvgRob {avg_rob:.3f} | Corr {avg_corr:.3f} | "
          f"macroF1 {metrics['macro_f1']:.3f}\n  -> {csv_path}")


if __name__ == "__main__":
    main()
