"""
main.py — CLI entry point for the modular benchmark.

Usage:
    # All optimizers on DermaMNIST (default)
    python -m code.main

    # Single optimizer
    python -m code.main --optimizer sam

    # Different dataset
    python -m code.main --dataset bloodmnist

    # Full multi-dataset sweep
    for ds in dermamnist bloodmnist pathmnist; do
        python -m code.main --dataset $ds --epochs 50 --seed 42
    done

    # Multi-seed for statistical significance
    for seed in 42 123 456; do
        python -m code.main --dataset dermamnist --seed $seed --epochs 50
    done
"""

import argparse
from pathlib import Path

from code.config import (
    DATASET_INFO, OPT_DEFAULTS, ALL_OPTIMIZERS,
    SHARED_LR, SHARED_RHO, SHARED_EPS, AWP_GAMMA,
    SHARED_EPOCHS, SHARED_BATCH_SIZE, SHARED_WEIGHT_DECAY, SHARED_SEED,
)
from code.datasets import get_loaders
from code.models import SUPPORTED_MODELS
from code.run import run_one, print_summary
from code.plots import plot_comparison


def get_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(
        description="MedMNIST Benchmark — SAM variants vs Adversarial Training")

    p.add_argument("--dataset",
                   default="dermamnist",
                   choices=list(DATASET_INFO.keys()),
                   help="Dataset to run experiments on (default: dermamnist)")

    p.add_argument("--optimizer",
                   default=["all"],
                   nargs="+",
                   choices=ALL_OPTIMIZERS + ["all"],
                   help="Optimizer(s) to run. Pass multiple: --optimizer sam asam at")

    p.add_argument("--model",
                   default=["resnet18"],
                   nargs="+",
                   choices=SUPPORTED_MODELS + ["all"],
                   help="Model(s) to run. 'all' runs every architecture. "
                        "Pass multiple: --model resnet18 vit (default: resnet18)")

    p.add_argument("--epochs",       type=int,   default=SHARED_EPOCHS)
    p.add_argument("--batch_size",   type=int,   default=SHARED_BATCH_SIZE)
    p.add_argument("--weight_decay", type=float, default=SHARED_WEIGHT_DECAY)
    p.add_argument("--seed",         type=int,   default=SHARED_SEED)
    p.add_argument("--lr",           type=float, default=SHARED_LR)
    p.add_argument("--rho",          type=float, default=SHARED_RHO)
    p.add_argument("--eps",          type=float, default=SHARED_EPS)
    p.add_argument("--results_dir",  type=str,   default="results")
    p.add_argument("--size",         type=int,   default=28, choices=[28, 64, 128, 224],
                   help="MedMNIST+ image size (default 28; 224 = higher-resolution check)")

    # DA-C2 ablation only (dualsam vs. uniform-ascent/fixed-beta variants) —
    # defaults below exactly reproduce every "dualsam" run so far. Only used
    # when --optimizer includes "dualsam" and a non-default value is passed.
    p.add_argument("--dualsam_ascent", type=str, default="asam",
                   choices=["asam", "sam", "none"],
                   help="dualsam only: weight-ascent geometry. 'asam' (default) = "
                        "DualSAM's adaptive scaling. 'sam' = uniform SAM ascent, "
                        "DA-C2 ablation only. 'none' = no weight-space ascent at "
                        "all (mixed loss only) -- the ablation arm isolating "
                        "whether the ascent adds anything beyond the mixed loss.")
    p.add_argument("--dualsam_beta_mode", type=str, default="adaptive",
                   choices=["adaptive", "fixed"],
                   help="dualsam only: 'adaptive' (default) = BetaController-"
                        "driven beta. 'fixed' = constant --dualsam_beta_fixed "
                        "throughout, DA-C2 ablation only.")
    p.add_argument("--dualsam_beta_fixed", type=float, default=0.5,
                   help="dualsam only: constant beta used when "
                        "--dualsam_beta_mode=fixed (ignored otherwise). Default 0.5.")
    p.add_argument("--awp_gamma", type=float, default=AWP_GAMMA,
                   help="awp only: relative weight-perturbation-size constant "
                        "for the real Wu et al. (2020) AT-AWP (their own "
                        "default: 1e-2).")
    p.add_argument("--wsam_mode", type=str, default="coupled",
                   choices=["coupled", "decoupled"],
                   help="wsam only: 'coupled' (default) = Yue et al. Algorithm 4, "
                        "blended gradient through SGD momentum, as in every "
                        "main-sweep run. 'decoupled' = Yue et al. Algorithm 2, "
                        "momentum on the clean gradient only and the sharpness "
                        "term applied outside it; results labelled 'wsam-decoupled'.")

    return p.parse_args()


def main():
    args   = parse_args()
    device = get_device()

    ds_cfg      = DATASET_INFO[args.dataset]
    class_names = ds_cfg["class_names"]
    num_classes = len(class_names)

    print(f"\n{'═'*64}")
    print(f"  Dataset  : {ds_cfg['display']}  ({args.dataset})")
    print(f"  Model    : {args.model}")
    print(f"  Classes  : {num_classes}  →  {class_names}")
    print(f"  Note     : {ds_cfg['note']}")
    print(f"  Device   : {device}")
    print(f"{'═'*64}")
    # Attention-based models run OOM at batch_size=256 during adversarial training
    # (7 PGD forward/backward passes × large attention maps at 224×224).
    # MaxViT uses multi-axis attention (local 8×8 + global grid) → worst case.
    #
    # ConvNeXt-T: not attention-based, but OOMs even on plain
    # SGD at batch_size=256 (its base memory footprint alone exceeds the
    # 22GB-class GPUs in this sweep), and was training at full 256 while every
    # other 224x224 architecture it's compared against already runs at a
    # reduced batch size -- a real batch/LR mismatch, not just a memory
    # workaround. 128 matches the other mid-tier architectures (swin/vit/pvt/
    # twins) rather than MaxViT's more aggressive 64.
    MODEL_BATCH_SIZE = {
        "maxvit":   64,
        "swin":     128,
        "vit":      128,
        "pvt":      128,
        "twins":    128,
        "convnext": 128,
    }

    models_to_run = (
        SUPPORTED_MODELS
        if "all" in args.model
        else args.model
    )
    opts_to_run = (
        ALL_OPTIMIZERS
        if "all" in args.optimizer
        else args.optimizer
    )

    # Print dataset info once (sizes may differ per model if batch_size changes,
    # but n_tr/n_val/n_te are dataset sizes, not loader-dependent).
    _ldr, _, _, n_tr, n_val, n_te = get_loaders(args.dataset, args.batch_size, size=args.size)
    del _ldr
    print(f"  Train: {n_tr:,}  |  Val: {n_val:,}  |  Test: {n_te:,}")

    histories_by_model = {}
    for model_name in models_to_run:
        bs = MODEL_BATCH_SIZE.get(model_name, args.batch_size)
        if bs != args.batch_size:
            print(f"\n  [batch_size] {model_name}: {args.batch_size} → {bs} "
                  f"(attention OOM guard)")
        print(f"\nLoading data for {model_name} (batch_size={bs})...")
        train_loader, val_loader, test_loader, _, _, _ = get_loaders(args.dataset, bs, size=args.size)

        model_hists = []
        for opt_name in opts_to_run:
            rho = args.rho if opt_name in ("sam", "asam", "gsam", "wsam", "crsam",
                                           "dualsam", "seq", "safer") else None
            h = run_one(
                opt_name=opt_name,
                lr=args.lr, rho=rho, eps=args.eps,
                epochs=args.epochs, weight_decay=args.weight_decay, seed=args.seed,
                train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
                num_classes=num_classes, class_names=class_names, dataset=args.dataset,
                out_root=args.results_dir, device=device,
                model_name=model_name,
                dualsam_ascent=args.dualsam_ascent,
                dualsam_beta_mode=args.dualsam_beta_mode,
                dualsam_beta_fixed=args.dualsam_beta_fixed,
                awp_gamma=args.awp_gamma,
                wsam_mode=args.wsam_mode,
            )
            model_hists.append(h)

        histories_by_model[model_name] = model_hists

        if len(model_hists) > 1:
            plot_comparison(model_hists, args.dataset, args.results_dir)

    for model_name, hists in histories_by_model.items():
        print_summary(hists, class_names, args.dataset, model_name=model_name)


if __name__ == "__main__":
    main()
