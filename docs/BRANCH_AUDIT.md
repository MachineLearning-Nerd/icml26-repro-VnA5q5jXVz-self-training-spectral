# Branch audit — VnA5q5jXVz

The repository originally used `orx/*` branch names. The names below preserve
the original experiment intent while making the public branch list readable.
All original branch tips were authored and committed by Dinesh Jinjala; the
published history is normalized to `MachineLearning-Nerd` during release.

| Original branch | Published branch | Purpose and evidence status |
| --- | --- | --- |
| `orx/locked-three-claim-baseline` | `baseline/three-claim-locked` | CPU/thread-locked starting point for the three linear claims; historical baseline, not a substitute for the current gate |
| `orx/teacher-calibration-small-batch-sgd` | `calibration/teacher-small-batch-sgd` | Small-batch SGD teacher calibration for the exploratory deep route; not promoted to evidence |
| `orx/teacher-calibration-adamw` | `calibration/teacher-adamw` | AdamW teacher calibration for the exploratory deep route; not promoted to evidence |
| `orx/faithful-resnet-50-cifar-10-pilot` | `experiment/resnet50-cifar10-pilot` | First literal ResNet-50/CIFAR-10 pilot and contract checks; incomplete, not reproduced status |
| `orx/cifar-stem-resnet-50-trajectory` | `experiment/cifar-stem-resnet50` | CIFAR-specific stem and thread experiments; architecture/engineering exploration |
| `orx/bounded-full-resnet-50-trajectory` | `experiment/bounded-resnet50` | Bounded full ResNet trajectory attempt; exploratory and outside the strict gate |
| `orx/adamw-full-resnet-50-trajectory` | `experiment/adamw-resnet50` | Full ResNet trajectory with AdamW and an independent checker; not accepted as complete paper evidence |
| `orx/single-process-loader-full-trajectory` | `experiment/single-process-resnet50` | Single-process loader workaround for worker stalls; engineering branch |
| `orx/bounded-two-worker-fp32-calibration` | `calibration/bounded-two-worker-fp32` | Bounded FP32 worker calibration; infrastructure only |
| `orx/bounded-two-worker-bf16-calibration` | `calibration/bounded-two-worker-bf16` | Bounded BF16 worker calibration; infrastructure only |
| `orx/bounded-eight-worker-nonpersistent-calibration` | `calibration/bounded-eight-worker` | Nonpersistent eight-worker loader calibration; infrastructure only |
| `orx/five-epoch-worker-recycle-calibration` | `calibration/five-epoch-recycle` | Worker-recycling calibration; infrastructure only |
| `main` | `main` | Current scoped audit, claim ledger, source pin, canonical gate, and public reproduction instructions |

## Release rule

The three linear claims are produced and checked from `main` by
`repro/src/verify_self_training.py`, `repro/src/cumulative_science_gate.py`,
and `repro/src/publication_gate.py`. The deep branches remain available as
provenance, but their existence does not change Claim 5 from `NOT_REPRODUCED`.

The original branch tips are preserved in the repository audit record and in
the release handoff. No branch named `orx/*` is part of the final public branch
namespace.
