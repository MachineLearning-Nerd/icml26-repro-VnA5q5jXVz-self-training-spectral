# Method

Route A uses an unmodified torchvision ResNet-50, including its standard ImageNet stem, because the paper says “a ResNet-50 architecture” without documenting a CIFAR-specific stem. A deterministic permutation partitions all 50,000 CIFAR-10 training images into five pairwise-disjoint 10,000-image subsets. Exactly 4,000 labels in the first subset are changed to a different uniformly selected class. Each later model receives hard predictions from its teacher on the next fresh subset and is initialized and trained from scratch.

The independently chosen training recipe is 15 epochs per model, batch size 256, SGD with learning rate 0.1, momentum 0.9, weight decay 5e-4, random crop/flip, and cosine decay. It was selected before observing reproduction results.

The verifier checks the ResNet-50 stage structure and parameter count, subset overlap, initialization hashes, CPU-only execution, and a non-vacuous U-shape predicate. It prints complete JSON and CSV payloads into the persistent run log.
