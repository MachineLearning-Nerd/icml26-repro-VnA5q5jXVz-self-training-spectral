# Claim 5 — ResNet-50 on CIFAR-10

## Exact contract

The paper reports that ResNet-50 self-distillation on five fresh CIFAR-10 subsets of 10,000 images produces a U-shaped clean-test-error trajectory at 40% symmetric initial label noise: `47.7%` at `t=0`, `43.6%` at `t=2`, and `45.0%` at `t=4`.

## Current verifier

`repro/src/verify_resnet_cifar10.py` supersedes the historical MLP/MNIST proxy. It verifies the literal ResNet-50 stage structure and parameter count, five pairwise-disjoint subsets, fresh initialization at every generation, CPU-only execution, and a non-vacuous trajectory predicate. The fixed experiment command is:

```bash
uv sync --frozen && uv run python repro/src/verify_self_training.py --output outputs/independent_verification.json && uv run python repro/src/publication_gate.py
```

Raw outputs are regenerated as `outputs/claim5_resnet.json` and `outputs/claim5_resnet.csv` and printed in full to the persistent run log.

## Status

`BLOCKED` pending Route B. Route A's literal ImageNet stem produced 82.41% clean-test error at t=0, far from the paper's 47.7%, and did not denoise. Route B tests the conventional CIFAR 3×3/stride-1 stem with no max-pool while keeping every other declared protocol choice fixed. The paper does not disclose epochs, optimizer, augmentation, batch size, seed, or stem adaptation.
