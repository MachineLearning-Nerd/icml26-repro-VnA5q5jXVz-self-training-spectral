# Limitations and deviations

- The paper omits all optimization hyperparameters and stem details.
- The eight-worker full route stalled after generation 2 epoch 7.
- The single-process full route received provider SIGTERM after generation 1 epoch 11.
- This generation-0 calibration cannot test the trajectory and is not claim evidence.
- CPU BF16 autocast may change optimization numerics relative to FP32.
- A future one-seed full route will not provide uncertainty intervals by itself.
- It tests the headline `n=10,000`, `η=0.4` trajectory, not the complete noise and sample-size sweeps.
- A failed trend under this disclosed recipe is inconclusive, not a falsification of the paper’s empirical claim.
