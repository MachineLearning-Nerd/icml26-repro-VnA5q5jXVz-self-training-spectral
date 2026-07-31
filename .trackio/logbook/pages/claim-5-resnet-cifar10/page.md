# Claim 5 — ResNet-50 on CIFAR-10

## Exact contract

The paper reports that ResNet-50 self-distillation on five fresh CIFAR-10 subsets of 10,000 images produces a U-shaped clean-test-error trajectory at 40% symmetric initial label noise: `47.7%` at `t=0`, `43.6%` at `t=2`, and `45.0%` at `t=4`.

## Current verifier

`repro/src/verify_resnet_cifar10.py` supersedes the historical MLP/MNIST proxy. It verifies the literal ResNet-50 stage structure and parameter count, five pairwise-disjoint subsets, fresh initialization at every generation, CPU-only execution, and a non-vacuous trajectory predicate. `repro/src/check_claim5_output.py` independently reloads and checks the raw trajectory and four controls. The fixed experiment command is:

```bash
uv sync --frozen && uv run python repro/src/verify_self_training.py --output outputs/independent_verification.json && uv run python repro/src/publication_gate.py
```

Raw outputs are regenerated as `outputs/claim5_resnet.json`, `outputs/claim5_resnet.csv`, and `outputs/claim5_independent_checker.json` and printed in full to the persistent run log.

## Status

`BLOCKED` pending the full trajectory. Route A's literal ImageNet stem produced 82.41% clean-test error at t=0. The CIFAR-stem/15-epoch SGD calibration remained near chance and was stopped before pseudo-labeling. The predeclared calibration bush then compared generation-0 teachers only: AdamW reached 56.80% clean accuracy versus 52.80% for small-batch SGD. The first full run stalled with eight workers persistent for a full model fit after generation 2 epoch 7; a single-process recovery received provider SIGTERM after generation 1 epoch 11. A two-worker, 10-epoch FP32 calibration reached 53.30% clean accuracy but took 2h31m, while restarting eight workers every epoch retained substantial overhead. This child keeps eight workers persistent within five-epoch blocks and then recycles them; it remains generation 0 only and cannot verify Claim 5. The paper does not disclose epochs, optimizer, augmentation, batch size, seed, stem adaptation, or data-loader worker policy.
