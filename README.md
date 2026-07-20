# Why Self-Training Helps and Hurts: Denoising vs. Signal Forgetting

Clean-room, CPU-only reproduction for OpenReview `VnA5q5jXVz` / arXiv
`2602.14029v1`.

The source paper studies ridgeless linear self-training: an initial estimator
is fitted to noisy labels and each later student is the minimum-norm fit to
fresh covariates labelled by its teacher. This package verifies all three live
claims in the paper's overparameterized spiked-covariance setting:

1. the stated deterministic risk / effective-noise recursion;
2. the U-shaped early-stopping trade-off; and
3. direction-dependent spectral survival of strong versus weak spikes.

## Faithfulness and scope

`source/arxiv/main_self.tex` is hash-pinned in `sources.json`. The package is
written independently from the published formulas; the source archive contains
no author code. The paper-scale synthetic configuration is `n=500`, `p=1000`,
10 independent trials, 16 iterates, `s in {5,25,100}`, signal power one, and
initial label-noise standard deviation one, as stated in the paper's Appendix
"Additional Experimental Details". It deliberately makes no claim about the
unreleased deep-learning experiment.

## Run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r repro/requirements.txt
.venv/bin/python repro/src/verify_self_training.py --output outputs/independent_verification.json
.venv/bin/python -m pytest -q repro/tests
.venv/bin/python repro/src/publication_gate.py
```

The final command fails closed unless the simulation, independent analytical
audit, controls, tests, hashes, and Trackio metadata are all present.
