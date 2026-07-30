# Source audit

See `../startup/source_audit.md`. The binding anchors are the paper’s “Real Data Experiments: ResNet-50 on CIFAR-10” section and Figure 6a.

The paper specifies architecture, dataset, subset size, label-noise ratios, fresh subsets, hard pseudo-label generation, students trained from scratch, four student iterations, and clean test error. It does not disclose the optimizer, learning-rate schedule, epochs, batch size, augmentation, seed, or whether the ImageNet stem is adapted to CIFAR resolution.
