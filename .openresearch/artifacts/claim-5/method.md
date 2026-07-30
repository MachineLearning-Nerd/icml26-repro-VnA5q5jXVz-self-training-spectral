# Method

Route B uses torchvision's ResNet-50 Bottleneck stages with the conventional CIFAR stem: a 3×3 stride-1 convolution and no max-pool. The paper says “a ResNet-50 architecture” without documenting its stem; Route A's literal ImageNet stem retained only 17.59% clean-test accuracy and is therefore a rejected interpretation, not a falsification. A deterministic permutation partitions all 50,000 CIFAR-10 training images into five pairwise-disjoint 10,000-image subsets. Exactly 4,000 labels in the first subset are changed to a different uniformly selected class. Each later model receives hard predictions from its teacher on the next fresh subset and is initialized and trained from scratch.

Calibration D trains only the initial noisy-label teacher for 30 epochs with batch size 64, SGD at learning rate 0.025, momentum 0.9, weight decay 5e-4, random crop/flip, and cosine decay. Before observing its result, clean-test accuracy of at least 35% was fixed as a non-vacuity gate. This calibration neither runs nor inspects a self-distillation trajectory.

The run uses Hugging Face `cpu-upgrade`, documented as 8 vCPU and 32 GB RAM, with PyTorch capped at eight threads. The verifier records both that documented allocation and the container's cgroup quota because host CPU visibility is not the allocated core count.

The verifier checks the ResNet-50 stage structure and parameter count, subset overlap, initialization hashes, CPU-only execution, and a non-vacuous U-shape predicate. It prints complete JSON and CSV payloads into the persistent run log.
