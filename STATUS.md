# Status — VnA5q5jXVz

## Current state

The scoped synthetic reproduction is complete and independently checked:

- three spiked linear-model claims are `VERIFIED_SCOPED`;
- six focused tests and the negative controls pass;
- the source TeX and committed CSV evidence are hash-bound; and
- the local publication gate passes its scoped checks.

## Strict boundary

The full-paper gate is `NOT_READY`. The iterated-GCV consistency claim and the
ResNet-50/CIFAR-10 experiment have no complete independent evidence in this
repository. No author-code parity or score forecast is claimed.

## Next work

Implement and independently check the iGCV claim, or run a faithful,
multi-seed ResNet-50/CIFAR-10 reproduction with all unspecified choices
declared. Until then, the current gate must remain scoped.
