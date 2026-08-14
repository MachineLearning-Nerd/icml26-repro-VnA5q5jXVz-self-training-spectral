# Source audit — VnA5q5jXVz

## Identity

- Title: *Why Self-Training Helps and Hurts: Denoising vs. Signal Forgetting*
- Authors: Mingqi Wu, Archer Y. Yang, and Qiang Sun
- OpenReview: `VnA5q5jXVz`
- arXiv: `2602.14029v1`
- Source archive: `https://export.arxiv.org/e-print/2602.14029v1`
- Archive SHA-256: `73686faa098e4f06c784f3f99ecaa46ddbe00b81ea7e284d2862c75dc64fc5e7`
- Active TeX: `source/arxiv/main_self.tex`
- Active TeX SHA-256: `f59c1df11bd564a79e7962f8b6d4797a65c09d9a8da99c84aeb2c27f0e79bad6`

The active TeX hash is checked by both the cumulative science gate and the
publication gate. The source archive declares a TeXLive 2025 / `pdflatex`
entry point in `source/arxiv/00README.json`.

## Paper claim anchors

- Claims 1–3: spiked-covariance risk recursion, multi-spike filtering, and the
  “Additional Experimental Details” protocol.
- Claim 4: the iterated GCV definition and the theorem labelled
  `iterated_gcv_consistency`.
- Claim 5: “Real Data Experiments: ResNet-50 on CIFAR-10”.

## Provenance boundary

`sources.json` records the implementation as clean-room because the pinned
source archive contains no author implementation. The code in `repro/src/`
was written independently from the source formulas. Therefore the results are
an independent audit, not a claim of matching author code.

## Reproduction boundary

The current evidence bundle covers only the CPU spiked linear protocol. It does
not include an iGCV implementation, a general-covariance GCV sweep, or a
complete faithful ResNet-50/CIFAR-10 run. Those omissions are represented as
`NOT_REPRODUCED` in the claim ledger and are required to keep the strict gate
closed.
