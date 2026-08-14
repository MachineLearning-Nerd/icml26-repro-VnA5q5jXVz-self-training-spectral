# Publication gate

The repository uses two levels of evidence.

## Scoped pass

`repro/src/cumulative_science_gate.py` validates the committed synthetic
evidence for Claims 1–3. It checks:

- paper and source identity;
- the active TeX SHA-256;
- the exact paper-scale dimensions and trial counts;
- the 200,000-cell recursion audit and controls;
- all three theory/finite-simulation early-stopping matches;
- the four-spike spectral ordering and correlation;
- the risk CSV row count and hash; and
- the declared clean-room provenance.

`repro/src/publication_gate.py` then runs the focused tests, rebuilds the
hash-bound evidence manifest, rejects stale full-ready markers, and writes the
canonical result to both:

- `publication_gate.json`
- `outputs/publication_gate.json`

These files must be byte-identical. A successful process exit means the scoped
checks passed, not that every paper component was reproduced.

## Strict status

The strict status remains `NOT_READY` while either of these is absent:

1. an independent implementation and check of the iterated-GCV consistency
   claim; or
2. a complete faithful, multi-seed ResNet-50/CIFAR-10 reproduction with all
   unspecified choices declared and its raw outputs checked.

The canonical gate sets `publication_gate_passed` to `false` for that reason.
It also sets `score_forecast` to `null`; no numerical forecast is justified by
the current evidence.

## Fresh-clone behavior

The gate reads committed evidence rather than hidden local paths or a private
experiment service. Run the generator first when regenerating outputs; then
run the focused tests and publication gate in the environment described by
`repro/requirements.txt`.
