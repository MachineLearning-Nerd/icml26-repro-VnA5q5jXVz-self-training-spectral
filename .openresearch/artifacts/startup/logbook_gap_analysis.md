# Claim-by-claim logbook gap analysis

Compared revisions:

- Current judged Space: `DineshAI/VnA5q5jXVz@c4d5caf3ab1b66d3be06254b166cefdeb2b98175`
- Reference judged Space: `vissutagunawan/VnA5q5jXVz@3bf50c9bb19c5ec38fa5bdb426d430c02ec62898`

The reference was inspected only as untrusted comparative context. Its reported results are not reused as evidence.

| Area | Current judged Space | Reference pattern | Campaign action |
| --- | --- | --- | --- |
| Claims 1–3 | Full-credit evidence, concise canonical pages, code and controls | Exact contracts, code/output inline, paired confidence intervals, multiple destructive controls, raw bucket links | Preserve current pages byte-for-byte and rerun in the cumulative gate. Add a current visibility matrix rather than replacing accepted evidence. |
| Claim 4 (iGCV) | Full-credit page with executable NumPy code and output, but limited raw-file discoverability | Not covered by the reference | Preserve and rerun. Add raw JSON, checker output, environment, and limitations to the current canonical surface. |
| Claim 5 | MLP/MNIST proxy labeled as verified; no ResNet-50/CIFAR-10 contract, raw link, independent checker, or paper-assumption audit | Not covered by the reference | Label the old page “Historical rejected baseline”. Add a new first-class ResNet-50/CIFAR-10 page with exact paper quantities, fixed command, raw CSV/JSON, uncertainty, destructive controls, checker, limitations, and nonzero failure behavior. |
| Navigation | Canonical index lists pages but does not identify the superseding verifier | Reference keeps one page per claim and puts verdict summaries near results | Put the current claim-5 page first, explicitly identify its code/revision, and link historical evidence separately. |
| Reviewer visibility | Several results are inline, but no complete claim visibility matrix | Reference exposes code, captured output, plots, and direct artifact links on each page | Add a matrix spanning all five claims and validate it from a fresh download without repository knowledge. |

The reference’s strongest scientific additions—paired intervals, anisotropy gates, rotation/swap controls, and explicit scale limits—will be independently implemented or retained only where they directly test this paper’s claim.
