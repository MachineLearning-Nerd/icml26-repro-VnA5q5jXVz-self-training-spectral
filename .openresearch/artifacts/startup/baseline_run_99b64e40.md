# Baseline run 99b64e40-6953-423e-9605-f0afb53034f2

- Selected backend/flavor: Hugging Face `cpu-upgrade`
- Estimated useful cores: 4
- Actual visible/affinity CPUs: 64 / 64
- BLAS cap: absent in this run
- Recorded verifier runtime: 12,273.149 seconds
- Provider status: `failed` (`Job timeout`)
- Scientific output: claims 1–3 metrics regenerated; six tests passed; fail-closed publication gate passed

This run is rejected as the baseline because its terminal provider status is failed and it severely oversubscribed the 64 visible CPUs. The provisional node is repaired in place by selecting CPU-only PyTorch wheels and capping BLAS at four threads. Its numerical output is diagnostic only and is not promoted as accepted evidence.
