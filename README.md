# SEQ-ASAM: learn the task first, then defend it

Code for *Learn the Task First, Then Defend It: Balancing Clean Accuracy and
Robustness in Adversarial Training of Medical Image Classifiers*.

SEQ-ASAM trains in two phases. Phase 1 (epochs 1..S) trains on clean images
with ASAM. Phase 2 (epochs S+1..T) restarts the optimizer and its learning-rate
schedule and runs PGD adversarial training with an attack budget that grows
linearly from eps/4 to eps.

The code compares SEQ-ASAM with eleven methods (SGD, Adam, SAM, ASAM, GSAM,
WSAM, CR-SAM, AT, TRADES, SAFER, delayed AT) on MedMNIST, and evaluates clean
accuracy, FGSM, PGD-linf, PGD-l2, AutoAttack and three image corruptions.

## Setup

```bash
pip install -r requirements.txt
```

The MedMNIST datasets are downloaded automatically on first use.

## Main comparison

All methods share one protocol: 50 epochs, SGD with momentum 0.9 (Adam for
`adam`), learning rate 0.05 with a cosine schedule to 1e-5, weight decay 1e-4,
rho = 0.4 for the sharpness-based methods, and 7-step PGD-linf at eps = 8/255
for the adversarial ones. These are the defaults in `code/config.py`.

```bash
# one method, one architecture, one seed
python -m code.main --dataset bloodmnist --model resnet18 --optimizer seq --seed 42

# the twelve methods of the paper on the three architectures
python -m code.main --dataset pathmnist --model resnet18 swin twins \
    --optimizer sgd adam sam asam gsam wsam crsam at trades safer dat seq --seed 42
```

Seeds used in the paper: 42, 123, 456, 789, 1000. Method keys: `seq` is
SEQ-ASAM, `dat` is delayed adversarial training, `at-warmup` is AT with a
5-epoch linear learning-rate warmup, and `--wsam_mode decoupled` gives the WSAM
variant used in the paper. Each run writes a folder and a row of
`results/{dataset}_results.csv`.

The higher-resolution check uses the 224x224 MedMNIST+ images:

```bash
python -m code.main --dataset bloodmnist --model resnet18 --optimizer seq --seed 42 --size 224
```

## AutoAttack

```bash
python -m code.evaluate --dataset bloodmnist --model resnet18 --method seq --seed 42
```

evaluates a trained checkpoint with standard AutoAttack (L-inf, eps = 8/255).

## Ablations of SEQ-ASAM

```bash
# switch epoch S (default T/2 = 25)
python scripts/seq_ablation.py --model resnet18 --seed 42 --switch 10
# final attack budget (the ramp still starts at a quarter of it)
python scripts/seq_ablation.py --model swin --seed 123 --eps_end 16/255
# remove one component: SGD in Phase 1, no restart, or no growing budget
python scripts/seq_ablation.py --model twins --seed 42 --phase1 sgd
python scripts/seq_ablation.py --model twins --seed 42 --restart no
python scripts/seq_ablation.py --model twins --seed 42 --ramp no
```

## Files

- `code/train.py`: training loops of all methods
- `code/run.py`: one training run (optimizer setup, SEQ-ASAM's two phases, evaluation)
- `code/evaluate.py`: clean, adversarial, corruption and AutoAttack evaluation
- `code/models.py`: architectures (torchvision and timm, trained from scratch)
- `sam_opt.py`: SAM, ASAM, GSAM, WSAM and CR-SAM optimizers
- `scripts/seq_ablation.py`: ablations of SEQ-ASAM

The code also supports methods and architectures that are not part of the
paper (DualSAM, AWP, ResNet-50, EfficientNet-B0, ConvNeXt-T, MaxViT-T, ViT-B/16,
PVT-v2-B2).

## License

MIT
