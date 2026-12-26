"""
config.py — Central configuration for datasets, optimizers, and hyperparameters.

To add a new dataset: add an entry to DATASET_INFO.
To add a new optimizer: add an entry to OPT_DEFAULTS.
To change shared hyperparameters: edit SHARED_* constants.
"""

# ---------------------------------------------------------------------------
# Shared hyperparameters (all methods use these for fair comparison)
# ---------------------------------------------------------------------------

SHARED_LR          = 0.05
SHARED_RHO         = 0.4
SHARED_EPS         = 8 / 255   # L∞ adversarial budget, raw [0,1] pixel space
                                # (normalisation happens inside the model, see
                                # models.py::_NormalizeWrapper — never in the
                                # attack/loader code)
AWP_GAMMA          = 1e-2      # Wu et al. (2020) AT-AWP's relative weight-
                                # perturbation-size constant (their Table 1
                                # caption: "For AT-AWP, gamma = 1e-2")
TRADES_BETA        = 6.0       # Zhang et al. (2019) TRADES, beta = 1/lambda;
                                # "We will set 1/lambda as either 1 or 6" (Sec. 5)
AT_WARMUP_EPOCHS   = 5         # "at-warmup" : linear lr warmup over
                                # epochs 1..5 (0.01, ..., 0.05), cosine over the rest
SHARED_EPOCHS      = 10
SHARED_BATCH_SIZE  = 256
SHARED_WEIGHT_DECAY = 1e-4
SHARED_SEED        = 42


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
# class_names: follow medmnist label order (index 0, 1, 2 …)
# mean / std:  dataset-specific, computed on training set
# grayscale:   True → transform repeats single channel to 3 for ResNet

DATASET_INFO = {
    "dermamnist": dict(
        display="DermaMNIST",
        # medmnist order: 0=AK, 1=BCC, 2=BKL, 3=DF, 4=MEL, 5=NV, 6=VASC
        class_names=["AK", "BCC", "BKL", "DF", "MEL", "NV", "VASC"],
        mean=(0.7631, 0.5460, 0.5706),
        std=(0.1404, 0.1520, 0.1693),
        grayscale=False,
        note="7-class skin lesion · severe imbalance (NV ~67%)",
    ),
    "bloodmnist": dict(
        display="BloodMNIST",
        class_names=["Baso", "Eosi", "Eryt", "ImGr", "Lymp", "Mono", "Neut", "Plat"],
        mean=(0.7943, 0.6597, 0.6962),
        std=(0.2153, 0.2426, 0.2692),
        grayscale=False,
        note="8-class blood cell microscopy · well balanced",
    ),
    "pathmnist": dict(
        display="PathMNIST",
        class_names=["Adip", "Back", "Debr", "Lymp", "Mucu", "SMus", "NCoM", "CASt", "CAEp"],
        mean=(0.7405, 0.5330, 0.7058),
        std=(0.1237, 0.1768, 0.1244),
        grayscale=False,
        note="9-class colorectal histology · ~90k train samples",
    ),
    "retinamnist": dict(
        display="RetinaMNIST",
        class_names=["No DR", "Mild", "Mod.", "Sev.", "Prolif."],
        mean=(0.5186, 0.2686, 0.1319),
        std=(0.3062, 0.1809, 0.1056),
        grayscale=False,
        note="5-class ordinal retinal grading · small dataset (~1k train)",
    ),
    "octmnist": dict(
        display="OCTMNIST",
        class_names=["CNV", "DME", "Drus", "Norm"],
        mean=(0.1889,),
        std=(0.1944,),
        grayscale=True,
        note="4-class retinal OCT · grayscale · ~97k train",
    ),
    "pneumoniamnist": dict(
        display="PneumoniaMNIST",
        class_names=["Normal", "Pneum."],
        mean=(0.5720,),
        std=(0.1676,),
        grayscale=True,
        note="Binary chest X-ray · grayscale",
    ),
}


# ---------------------------------------------------------------------------
# Optimizer registry
# ---------------------------------------------------------------------------
# rho=None → method does not use weight perturbation

OPT_DEFAULTS = {
    "sgd":   dict(lr=SHARED_LR, rho=None),
    "adam":  dict(lr=SHARED_LR, rho=None),
    "sam":   dict(lr=SHARED_LR, rho=SHARED_RHO),
    "asam":  dict(lr=SHARED_LR, rho=SHARED_RHO),
    "gsam":  dict(lr=SHARED_LR, rho=SHARED_RHO),
    "wsam":  dict(lr=SHARED_LR, rho=SHARED_RHO),
    "crsam": dict(lr=SHARED_LR, rho=SHARED_RHO),
    "at":      dict(lr=SHARED_LR, rho=None),
    "dualsam": dict(lr=SHARED_LR, rho=SHARED_RHO),
    "awp":     dict(lr=SHARED_LR, rho=None, gamma=AWP_GAMMA),  # Wu et al. (2020)
                                                                # real AT-AWP
    "seq":     dict(lr=SHARED_LR, rho=SHARED_RHO),
    "safer":   dict(lr=SHARED_LR, rho=SHARED_RHO),
    "dat":     dict(lr=SHARED_LR, rho=None),   # Gupta et al. (2020) Delayed AT,
                                               # Algorithm 1 -- SEQ ablation
    "trades":  dict(lr=SHARED_LR, rho=None, beta=TRADES_BETA),  # Zhang et al. (2019),
                                               # TRADES baseline
    "at-warmup": dict(lr=SHARED_LR, rho=None),  # AT + 5-epoch linear lr warmup
                                               # AT unchanged otherwise
}

ALL_OPTIMIZERS = list(OPT_DEFAULTS.keys())
