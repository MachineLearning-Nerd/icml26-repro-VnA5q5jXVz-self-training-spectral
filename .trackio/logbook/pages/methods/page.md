# Methods


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_cd01309fcb0f", "created_at": "2026-07-20T08:04:27+00:00", "title": "Protocol"}
-->
Clean-room implementation of Algorithm 1 from the hash-pinned arXiv TeX. The source contains no author implementation. For each source-paper spike s in {5,25,100}, the run uses n=500, p=1000, 10 independent trials, label-noise standard deviation 1, and t=0..15. At each student step, a fresh Gaussian covariance-design is drawn and the minimum-norm row-space projection is applied by thin QR; no p-by-p projector is materialized. Risk is measured both exactly under the known population covariance and on an independent 2,000-point test set.
