"""
run.py — Orchestrates a single optimizer run and prints the summary table.

run_one()      — builds optimizer + scheduler, trains, evaluates, saves results
print_summary() — Table-2-style console output across all methods
"""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from sam_opt import SAM, GSAM, WSAM, CRSAM

from code.config import SHARED_EPS, DATASET_INFO, AWP_GAMMA, TRADES_BETA, AT_WARMUP_EPOCHS
from code.models import build_model, SUPPORTED_MODELS
from code.train import (train_standard, train_sam, train_at, train_dualsam,
                             train_awp, train_crsam, train_trades,
                             train_safer_step, measure_layer_sharpness,
                             select_safer_params,
                             BetaController, quick_fgsm_acc)
from code.evaluate import evaluate, evaluate_robust, compute_metrics
from code.plots import plot_curves, plot_confusion


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one(opt_name, lr, rho, eps, epochs, weight_decay, seed,
            train_loader, val_loader, test_loader,
            num_classes, class_names, dataset,
            out_root, device, model_name="resnet18",
            dualsam_ascent="asam", dualsam_beta_mode="adaptive", dualsam_beta_fixed=0.5,
            awp_gamma=None, wsam_mode="coupled"):
    """
    Train one optimizer on one dataset and save all results.

    Parameters
    ----------
    num_classes : int   — number of output classes for this dataset
    class_names : list  — display names per class (medmnist label order)
    dataset     : str   — dataset key (used in run folder name and to look up
                          normalisation stats)
    model_name  : str   — architecture key (see code.models.SUPPORTED_MODELS)
    dualsam_ascent : str — "dualsam" only: "asam" (default, adaptive scaling),
                          "sam" (uniform ascent, DA-C2 ablation), or "none"
                          (no weight-space ascent at all -- mixed loss only,
                          isolates whether the ascent adds anything beyond
                          the mixed loss itself)
    dualsam_beta_mode : str — "dualsam" only: "adaptive" (default,
                          BetaController) or "fixed"
    dualsam_beta_fixed : float — constant beta used when dualsam_beta_mode="fixed"
    awp_gamma   : float — "awp" (real Wu et al. AT-AWP) only: relative
                          weight-perturbation-size constant. Defaults to
                          config.AWP_GAMMA when not passed explicitly.
    wsam_mode   : str — "wsam" only: "coupled" (default, Yue et al. Algorithm 4,
                          what every main-sweep WSAM run used) or "decoupled"
                          (Yue et al. Algorithm 2, sharpness term outside the
                          momentum). Non-default runs are labelled
                          "wsam-decoupled" so they never collide with "wsam".

    Defaults reproduce the exact behaviour of every run so far (adaptive
    ASAM ascent, BetaController-driven beta) — these params exist only for
    the DA-C2 ablation (dualsam vs. uniform-ascent variants) and never change
    results for any call site that doesn't pass them explicitly.
    """
    set_seed(seed)
    torch.backends.cudnn.benchmark = True   # O2: auto-tune conv kernels for fixed input size

    # Distinct label for non-default DualSAM variants so ablation runs land
    # in their own result rows/folders instead of colliding with the
    # existing "dualsam" results. No-op for every other optimizer and for
    # the default dualsam_ascent="asam"/dualsam_beta_mode="adaptive" combination.
    csv_opt_name = opt_name
    if opt_name == "dualsam":
        if dualsam_ascent != "asam":
            csv_opt_name += f"-{dualsam_ascent}"
        if dualsam_beta_mode != "adaptive":
            csv_opt_name += f"-beta{dualsam_beta_fixed}"
    if opt_name == "wsam" and wsam_mode != "coupled":
        csv_opt_name += f"-{wsam_mode}"

    run_name = (
        f"{dataset}_{model_name}_{csv_opt_name}_lr{lr}"
        + (f"_rho{rho}" if rho is not None else "")
        + f"_ep{epochs}_seed{seed}"
    )
    out_dir = Path(out_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = DATASET_INFO[dataset]
    mean, std = ds_cfg["mean"], ds_cfg["std"]
    if ds_cfg["grayscale"]:
        mean, std = mean * 3, std * 3   # match the loader's grayscale-repeat step
    model     = build_model(model_name, num_classes, device, mean, std)
    criterion = nn.CrossEntropyLoss()

    # ----------------------------------------------------------------
    # Build optimizer
    # ----------------------------------------------------------------
    base_opt = None
    seq_sam_opt = seq_sam_sched = seq_sgd_opt = seq_sgd_sched = None
    seq_switch = epochs // 2
    if opt_name == "seq" and seq_switch < 1:
        raise ValueError(
            f"seq requires epochs>=2 (Phase 1 needs at least one real epoch "
            f"to produce the checkpoint Phase 2 loads); got epochs={epochs}.")

    if opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                    momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer

    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
        base_opt  = optimizer

    elif opt_name == "sam":
        optimizer = SAM(model.parameters(), torch.optim.SGD,
                        rho=rho, adaptive=False,
                        lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "asam":
        optimizer = SAM(model.parameters(), torch.optim.SGD,
                        rho=rho, adaptive=True,
                        lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "gsam":
        optimizer = GSAM(model.parameters(), torch.optim.SGD,
                         rho=rho, alpha=0.1,
                         lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "wsam":
        optimizer = WSAM(model.parameters(), torch.optim.SGD,
                         rho=rho, gamma=0.8, decoupled=(wsam_mode == "decoupled"),
                         lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "crsam":
        optimizer = CRSAM(model.parameters(), torch.optim.SGD,
                          rho=rho, alpha=0.1, beta=0.01,
                          lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "dualsam":
        # ASAM (adaptive=True) by default — adaptive scaling more stable when
        # combined with PGD input perturbation. dualsam_ascent="sam" switches
        # to uniform SAM (adaptive=False); dualsam_ascent="none" skips ascent
        # entirely (train_dualsam's no_ascent flag) -- the adaptive setting
        # here is irrelevant in that case since the ascent step never runs.
        optimizer = SAM(model.parameters(), torch.optim.SGD,
                        rho=rho, adaptive=(dualsam_ascent == "asam"),
                        lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "awp":
        # Real Wu et al. (2020) AT-AWP -- plain SGD as the base optimizer;
        # train_awp() manages the weight perturbation itself (see train.py),
        # not via the SAM first_step/second_step interface.
        optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                    momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer

    elif opt_name == "safer":
        # Phase 1: full-model PGD-AT; Phase 2: SAM on top-K sharpest layers
        optimizer = SAM(model.parameters(), torch.optim.SGD,
                        rho=rho, adaptive=False,
                        lr=lr, momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer.base_optimizer

    elif opt_name == "seq":
        # Phase 1: ASAM on clean — Phase 2: PGD-AT
        seq_sam_opt   = SAM(model.parameters(), torch.optim.SGD,
                            rho=rho, adaptive=True,
                            lr=lr, momentum=0.9, weight_decay=weight_decay)
        seq_sam_sched = CosineAnnealingLR(seq_sam_opt.base_optimizer,
                                          T_max=seq_switch, eta_min=1e-5)
        seq_sgd_opt   = torch.optim.SGD(model.parameters(), lr=lr,
                                        momentum=0.9, weight_decay=weight_decay)
        seq_sgd_sched = CosineAnnealingLR(seq_sgd_opt,
                                          T_max=epochs - seq_switch, eta_min=1e-5)
        optimizer = None
        base_opt  = None

    else:  # "at", "at-warmup", "dat", "trades" (plain SGD, as AT)
        # "dat": Gupta et al. (CVPRW 2020) Delayed Adversarial Training,
        # Algorithm 1 -- one SGD optimizer and one cosine schedule for the
        # whole run; natural training up to epoch dat_switch, then PGD-AT at
        # the full eps. No restart and no eps ramp (the two things SEQ adds,
        # besides its ASAM Phase 1).
        optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                    momentum=0.9, weight_decay=weight_decay)
        base_opt  = optimizer

    scheduler = (None if opt_name == "seq"
                 else CosineAnnealingLR(base_opt, T_max=epochs, eta_min=1e-5))
    if opt_name == "at-warmup":
        # AT with a linear lr warmup, stepped per epoch like every
        # schedule here: epochs 1..W at lr*(1/W, 2/W, ..., 1), then cosine from
        # lr to 1e-5 over the remaining epochs - W. Training is train_at, unchanged.
        W = AT_WARMUP_EPOCHS
        scheduler = SequentialLR(
            base_opt,
            [LinearLR(base_opt, start_factor=1 / W, end_factor=1.0, total_iters=W - 1),
             CosineAnnealingLR(base_opt, T_max=epochs - W, eta_min=1e-5)],
            milestones=[W])

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------
    history = dict(
        run_name=run_name, optimizer=csv_opt_name, model=model_name,
        dataset=dataset, lr=lr, rho=rho, epochs=epochs, seed=seed,
        train_loss=[], val_loss=[], train_acc=[], val_acc=[], epoch_times=[],
    )
    best_val_acc   = 0.0   # kept for SEQ's phase-1 logging line only
    last_ckpt      = out_dir / "best_model.pth"   # filename kept for downstream compatibility
    run_start      = time.time()
    pgd_steps      = 7   # shared across AT/DualSAM/AWP/SAFER — recorded in hyperparameters below

    # SAFER state (Gopal et al., ICCV 2025)
    safer_pretrain   = max(1, epochs // 5)   # 20% of budget for PGD-AT warm-up
    safer_interval   = 10                     # re-measure sharpness every N epochs
    safer_top_k      = 0.05                   # top 5% of modules
    safer_sel_params = set()                  # populated after Phase 1
    safer_modules    = set()

    # DAT switching point S (Gupta et al. Algorithm 1, chosen in advance):
    # the same epoch SEQ switches at. Their Algorithm 2 (automatic switch when
    # the training loss is within D% of the last W epochs' mean) is not used:
    # under our cosine schedule the loss never plateaus early, and with their
    # early-stopping values (W=5, D=5%) it would switch at epoch 39-50.
    dat_switch       = epochs // 2

    # DualSAM adaptive beta (BetaController) — skipped when
    # dualsam_beta_mode="fixed", in which case dualsam_beta_now is never
    # reassigned and stays at dualsam_beta_fixed.
    dualsam_beta_ctrl = (BetaController()
                        if (opt_name == "dualsam" and dualsam_beta_mode == "adaptive") else None)
    dualsam_beta_now  = (dualsam_beta_fixed if (opt_name == "dualsam" and dualsam_beta_mode == "fixed")
                        else 0.5)   # value used in the current epoch (updated after val)
    gamma = awp_gamma if awp_gamma is not None else AWP_GAMMA

    print(f"\n{'─'*64}")
    print(f"  {dataset.upper()} | {model_name.upper()} | {csv_opt_name.upper()} | "
          f"lr={lr}" + (f" rho={rho}" if rho else "") +
          f" | epochs={epochs} seed={seed}")
    print(f"{'─'*64}")

    # Fetched once, not per-epoch: val_loader has shuffle=False, so every
    # quick_fgsm_acc() call would otherwise re-fetch this exact same batch
    # through a num_workers=8 loader every time (see quick_fgsm_acc's docstring).
    val_batch = next(iter(val_loader)) if opt_name in ("dualsam", "at", "awp", "trades",
                                                              "at-warmup") else None

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        if opt_name in ("sam", "asam", "gsam", "wsam"):
            tr_loss, tr_acc = train_sam(
                model, train_loader, optimizer, criterion, scheduler, device)

        elif opt_name == "crsam":
            tr_loss, tr_acc = train_crsam(
                model, train_loader, optimizer, criterion, scheduler, device)

        elif opt_name == "at":
            tr_loss, tr_acc = train_at(
                model, train_loader, optimizer, criterion, scheduler, device,
                eps=eps, pgd_steps=pgd_steps)

        elif opt_name == "at-warmup":
            tr_loss, tr_acc = train_at(
                model, train_loader, optimizer, criterion, scheduler, device,
                eps=eps, pgd_steps=pgd_steps)

        elif opt_name == "trades":
            tr_loss, tr_acc = train_trades(
                model, train_loader, optimizer, criterion, scheduler, device,
                eps=eps, pgd_steps=pgd_steps, beta=TRADES_BETA)

        elif opt_name == "dualsam":
            tr_loss, tr_acc = train_dualsam(
                model, train_loader, optimizer, criterion, scheduler, device,
                eps=eps, pgd_steps=pgd_steps, beta=dualsam_beta_now,
                no_ascent=(dualsam_ascent == "none"))

        elif opt_name == "awp":
            tr_loss, tr_acc = train_awp(
                model, train_loader, optimizer, criterion, scheduler, device,
                eps=eps, gamma=gamma, pgd_steps=pgd_steps)

        elif opt_name == "safer":
            if epoch <= safer_pretrain:
                # Phase 1: full-model PGD-AT with plain SGD (paper Sec. 3.2)
                # SAM wrapper is only active in Phase 2; use inner SGD here.
                tr_loss, tr_acc = train_at(
                    model, train_loader, optimizer.base_optimizer, criterion, scheduler, device,
                    eps=eps, pgd_steps=pgd_steps)
            else:
                # Phase 2: layer-selective SAM on adversarial loss
                phase2_ep = epoch - safer_pretrain
                if phase2_ep == 1 or (phase2_ep % safer_interval == 1):
                    sharpness = measure_layer_sharpness(
                        model, train_loader, criterion, device, eps, pgd_steps=pgd_steps)
                    safer_sel_params, safer_modules = select_safer_params(
                        model, sharpness, top_k_pct=safer_top_k)
                    top5 = sorted(safer_modules)[:5]
                    print(f"  [SAFER] ep{epoch}: selected {len(safer_modules)} modules "
                          f"— {top5}{'...' if len(safer_modules) > 5 else ''}")
                tr_loss, tr_acc = train_safer_step(
                    model, train_loader, optimizer, criterion, device,
                    eps=eps, selected_params=safer_sel_params, pgd_steps=pgd_steps)
                scheduler.step()

        elif opt_name == "seq":
            if epoch <= seq_switch:
                tr_loss, tr_acc = train_sam(
                    model, train_loader, seq_sam_opt, criterion, seq_sam_sched, device)
            else:
                if epoch == seq_switch + 1:
                    # Start Phase 2 from Phase 1's final epoch (last-epoch
                    # convention, uniform across all methods -- see run.py's
                    # checkpoint-selection comment below).
                    model.load_state_dict(torch.load(last_ckpt, map_location=device))
                    print(f"  [SEQ] Phase 1→2: restored Phase 1's final model "
                          f"(val={best_val_acc:.3f})")
                # Curriculum ε: ε/4 → ε linearly over Phase 2
                progress = (epoch - seq_switch) / (epochs - seq_switch)
                curr_eps = eps * (0.25 + 0.75 * progress)
                tr_loss, tr_acc = train_at(
                    model, train_loader, seq_sgd_opt, criterion, seq_sgd_sched, device,
                    eps=curr_eps, pgd_steps=pgd_steps)

        elif opt_name == "dat":
            if epoch <= dat_switch:
                tr_loss, tr_acc = train_standard(
                    model, train_loader, optimizer, criterion, scheduler, device)
            else:
                tr_loss, tr_acc = train_at(
                    model, train_loader, optimizer, criterion, scheduler, device,
                    eps=eps, pgd_steps=pgd_steps)

        else:  # sgd, adam
            tr_loss, tr_acc = train_standard(
                model, train_loader, optimizer, criterion, scheduler, device)

        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        # DualSAM: adapt beta based on EMA signals for both nat acc and robustness.
        # quick_fgsm_acc here feeds BetaController / logging only -- it is NOT
        # used for checkpoint selection (see below).
        extra_str = ""

        if opt_name == "dualsam":
            val_fgsm = quick_fgsm_acc(model, val_batch, criterion, device, eps)
            history.setdefault("dualsam_beta_history", []).append(dualsam_beta_now)
            history.setdefault("dualsam_val_fgsm_history", []).append(val_fgsm)
            if dualsam_beta_mode == "adaptive":
                dualsam_beta_now = dualsam_beta_ctrl.step(val_acc, val_fgsm)
            # else: dualsam_beta_mode == "fixed" — dualsam_beta_now stays at dualsam_beta_fixed
            extra_str = f" | rob={val_fgsm:.3f} β→{dualsam_beta_now:.3f}"

        elif opt_name in ("at", "awp", "trades", "at-warmup"):
            val_fgsm = quick_fgsm_acc(model, val_batch, criterion, device, eps)
            history.setdefault(f"{opt_name}_val_fgsm_history", []).append(val_fgsm)
            extra_str = f" | rob={val_fgsm:.3f}"

        # Checkpoint selection: last epoch, uniform across all methods (matches
        # Madry et al./TRADES's own reporting convention; checked against our
        # own runs that robust overfitting is real but modest, 0 to ~4 NRR
        # points, in this 50-epoch regime — accepted trade-off for a simple,
        # uniform, easy-to-defend rule with no method-specific special-casing).
        # Only actually written for the final epoch (or, for SEQ, also at the
        # Phase 1/2 boundary it reads back mid-loop) -- every other epoch's
        # save would just be overwritten before ever being read, wasted I/O
        # across up to hundreds of runs with checkpoints as large as ViT-B/16.
        if epoch == epochs or (opt_name == "seq" and epoch == seq_switch):
            torch.save(model.state_dict(), last_ckpt)

        if val_acc > best_val_acc:
            best_val_acc = val_acc   # kept for SEQ Phase-2 restore logging

        epoch_time = time.time() - t0
        history["epoch_times"].append(epoch_time)

        print(f"  ep {epoch:3d}/{epochs} | "
              f"tr {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {val_loss:.4f}/{val_acc:.3f} | "
              f"{epoch_time:.1f}s{extra_str}")

    train_time_total = sum(history["epoch_times"])

    # ----------------------------------------------------------------
    # Final evaluation on the last-epoch checkpoint
    # ----------------------------------------------------------------
    test_start = time.time()
    model.load_state_dict(torch.load(last_ckpt, map_location=device))
    test_loss, test_acc, test_labels, test_preds, test_probs = evaluate(
        model, test_loader, criterion, device)

    metrics = compute_metrics(test_labels, test_preds, class_names)
    cm      = confusion_matrix(test_labels, test_preds)

    print("  Evaluating robustness...", end="", flush=True)
    eps_l2 = 128 / 255
    rob_fgsm,    preds_fgsm   = evaluate_robust(model, test_loader, criterion, device,
                                                eps=eps, norm="fgsm")
    rob_linf,    preds_linf   = evaluate_robust(model, test_loader, criterion, device,
                                                eps=eps, norm="linf", steps=10)
    rob_l2,      preds_l2     = evaluate_robust(model, test_loader, criterion, device,
                                                eps=eps_l2, norm="l2", steps=10)
    avg_rob = (rob_fgsm + rob_linf + rob_l2) / 3
    print(" done.")

    print("  Evaluating corruption robustness...", end="", flush=True)
    corr_gnoise, preds_gnoise = evaluate_robust(model, test_loader, criterion, device,
                                               norm="gaussian_noise")
    corr_sp,     preds_sp     = evaluate_robust(model, test_loader, criterion, device,
                                               norm="salt_pepper")
    corr_blur,   preds_blur   = evaluate_robust(model, test_loader, criterion, device,
                                               norm="gaussian_blur")
    avg_corr = (corr_gnoise + corr_sp + corr_blur) / 3
    print(" done.")

    test_time     = time.time() - test_start
    total_run_time = time.time() - run_start

    # Full hyperparameter record for this run, method-specific knobs included
    # (pulled from the actual optimizer instance where available, so this
    # can't drift out of sync with what was really used).
    hyperparameters = dict(
        opt_name=opt_name, model_name=model_name, dataset=dataset,
        lr=lr, rho=rho, eps=eps, epochs=epochs,
        weight_decay=weight_decay, seed=seed,
        batch_size=getattr(train_loader, "batch_size", None),
        pgd_steps=pgd_steps,
    )
    if opt_name == "gsam":
        hyperparameters["alpha"] = optimizer.alpha
    elif opt_name == "wsam":
        hyperparameters["gamma"] = optimizer.gamma
        hyperparameters["wsam_mode"] = wsam_mode
    elif opt_name == "crsam":
        hyperparameters["alpha"] = optimizer.alpha
        hyperparameters["beta"]  = optimizer.beta
    elif opt_name == "dualsam":
        hyperparameters["dualsam_ascent"]     = dualsam_ascent
        hyperparameters["dualsam_beta_mode"]  = dualsam_beta_mode
        hyperparameters["dualsam_beta_fixed"] = dualsam_beta_fixed
    elif opt_name == "awp":
        hyperparameters["gamma"] = gamma
    elif opt_name == "safer":
        hyperparameters["safer_pretrain"] = safer_pretrain
        hyperparameters["safer_interval"] = safer_interval
        hyperparameters["safer_top_k"]    = safer_top_k
    elif opt_name == "seq":
        hyperparameters["seq_switch"] = seq_switch
    elif opt_name == "dat":
        hyperparameters["dat_switch"] = dat_switch
    elif opt_name == "trades":
        hyperparameters["trades_beta"]     = TRADES_BETA
        hyperparameters["trades_loss"]     = "KL (official code)"
        hyperparameters["trades_init_std"] = 0.001
    elif opt_name == "at-warmup":
        hyperparameters["warmup_epochs"]  = AT_WARMUP_EPOCHS
        hyperparameters["warmup_type"]    = "linear, per epoch (lr/W ... lr), then cosine"
    # MedMNIST+ image size of this run (28 everywhere except the 224 check)
    hyperparameters["image_size"] = getattr(train_loader.dataset, "size", 28)

    # Per-sample predictions for hypothesis testing (McNemar, bootstrap CI, etc.)
    np.savez_compressed(
        out_dir / "predictions.npz",
        y_true       = test_labels,    # (N,)       ground-truth class indices
        y_prob       = test_probs,     # (N, C)     softmax probabilities (clean)
        y_pred_clean = test_preds,     # (N,)       clean predictions
        y_pred_fgsm  = preds_fgsm,    # (N,)       FGSM predictions
        y_pred_linf  = preds_linf,    # (N,)       L∞-PGD predictions
        y_pred_l2    = preds_l2,      # (N,)       L2-PGD predictions
        y_pred_gnoise= preds_gnoise,  # (N,)       Gaussian-noise predictions
        y_pred_sp    = preds_sp,      # (N,)       salt-and-pepper predictions
        y_pred_blur  = preds_blur,    # (N,)       Gaussian-blur predictions
    )

    history.update(dict(
        hyperparameters=hyperparameters,
        train_time_total=train_time_total, test_time=test_time,
        total_run_time=total_run_time,
        test_loss=test_loss, test_acc=test_acc,
        balanced_acc=metrics["balanced_acc"],
        macro_f1=metrics["macro_f1"],
        per_class=metrics["per_class"],
        best_val_acc=best_val_acc,
        rob_fgsm=rob_fgsm, rob_linf=rob_linf,
        rob_l2=rob_l2, avg_rob=avg_rob,
        corr_gnoise=corr_gnoise, corr_sp=corr_sp,
        corr_blur=corr_blur, avg_corr=avg_corr,
    ))

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    _append_csv_row(history, Path(out_root) / f"{dataset}_results.csv")

    plot_curves(history, out_dir / "curves.png")
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png", run_name)

    return history


# ---------------------------------------------------------------------------
# CSV accumulator — one row per run, appends across seeds and restarts
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "dataset", "model", "optimizer", "seed", "epochs", "lr", "rho",
    "test_acc", "balanced_acc", "macro_f1", "best_val_acc",
    "rob_fgsm", "rob_linf", "rob_l2", "avg_rob",
    "corr_gnoise", "corr_sp", "corr_blur", "avg_corr",
    "train_time_total", "test_time", "total_run_time",
]

def _append_csv_row(h: dict, csv_path: Path):
    """Append one result row to the dataset-level CSV (creates file + header if new)."""
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: h.get(k, float("nan")) for k in _CSV_FIELDS})


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(all_histories, class_names, dataset, model_name=None):
    W   = 120
    sep = "─" * W
    model_label = (model_name or all_histories[0].get("model", "")).upper()

    print(f"\n{'═'*W}")
    print(f"  {dataset.upper()}  [{model_label}] — Natural & Robust Accuracy".center(W))
    print(f"  ε(L∞)=8/255   ε(L2)=128/255   attacks at TEST time only".center(W))
    print(f"{'═'*W}")
    print(f"  {'Method':<8} {'Natural':>9} {'FGSM':>9} {'L∞-PGD':>9} "
          f"{'L2-PGD':>9} {'Avg Rob':>9} {'Bal Acc':>9} {'Macro F1':>9} "
          f"{'G.Noise':>9} {'Salt&Pep':>9} {'G.Blur':>9} {'Avg Corr':>9}")
    print(sep)

    for h in all_histories:
        name = h["optimizer"].upper()
        print(f"  {name:<8} "
              f"{h['test_acc']:>9.1%} "
              f"{h.get('rob_fgsm',    float('nan')):>9.1%} "
              f"{h.get('rob_linf',    float('nan')):>9.1%} "
              f"{h.get('rob_l2',      float('nan')):>9.1%} "
              f"{h.get('avg_rob',     float('nan')):>9.1%} "
              f"{h['balanced_acc']:>9.1%} "
              f"{h['macro_f1']:>9.1%} "
              f"{h.get('corr_gnoise', float('nan')):>9.1%} "
              f"{h.get('corr_sp',     float('nan')):>9.1%} "
              f"{h.get('corr_blur',   float('nan')):>9.1%} "
              f"{h.get('avg_corr',    float('nan')):>9.1%}")
    print(sep)

    print(f"\n  Per-class F1".center(W))
    print(sep)
    header = f"  {'Class':<10}" + "".join(
        f"{h['optimizer'].upper():>9}" for h in all_histories)
    print(header)
    print(sep)
    for cls in class_names:
        row = f"  {cls:<10}"
        for h in all_histories:
            f1 = h.get("per_class", {}).get(cls, {}).get("f1-score", float("nan"))
            row += f"{f1:>9.1%}"
        print(row)
    print(f"{'═'*W}\n")
