# Source audit

- Paper: *Why Self-Training Helps and Hurts: Denoising vs. Signal Forgetting*
- arXiv: `2602.14029v1`
- Retrieved: 2026-07-30
- URL: `https://export.arxiv.org/e-print/2602.14029`
- HTTP User-Agent: `OpenResearch-Reproduction/1.0 (contact: DineshAI)`
- Source archive SHA-256: `73686faa098e4f06c784f3f99ecaa46ddbe00b81ea7e284d2862c75dc64fc5e7`
- Active TeX SHA-256: `f59c1df11bd564a79e7962f8b6d4797a65c09d9a8da99c84aeb2c27f0e79bad6`
- Repository TeX comparison: byte-identical to the retrieved archive

## Claim anchors

- Claims 1–3: Theorems 3.2 and 3.6, Corollaries 3.3 and 3.4, Figure 1, and Appendix “Additional Experimental Details”.
- Claim 4: Equation 12 and Theorem 4.3. The theorem is uniform over a compact regularization interval and simultaneous over the finite iteration horizon under its bounded-aspect-ratio and uniformly well-conditioned covariance assumptions.
- Claim 5: Section “Real Data Experiments: ResNet-50 on CIFAR-10” and Figure 6. The paper uses ResNet-50, CIFAR-10, fresh independent subsets, a teacher trained on `n` noisy labels, students trained from scratch on hard pseudo-labels, and `t=1,…,4`.

## Exact deep-network quantities

For the noise sweep, `n=10,000` and `η∈{0.4,0.6,0.8}`. At `η=0.4`, the paper reports clean-test error `47.7%` at `t=0`, `43.6%` at `t=2`, and `45.0%` at `t=4`. At `η=0.8`, it reports a monotone decrease over the measured horizon. For the size sweep, `η=0.6`; the text identifies `n=10,000` as the largest condition but does not enumerate every smaller `n` or provide training hyperparameters.

The deep-network statement is empirical, not a universally quantified theorem. A faithful reproduction must use the named architecture and dataset and must report any unspecified optimization choices as deviations.
