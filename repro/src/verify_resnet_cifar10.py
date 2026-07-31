#!/usr/bin/env python3
"""Faithful CPU reproduction of the paper's ResNet-50/CIFAR-10 trajectory."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "8"

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[2]
SEED = 26_021_429
SAMPLE_SIZE = 10_000
NOISE_RATIO = 0.4
GENERATIONS = 4
EPOCHS = 10
BATCH_SIZE = 128
WORKERS = 2
CALIBRATION_ONLY = True
USE_CPU_BF16 = True
MIN_CALIBRATION_ACCURACY = 0.35
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: transforms.Compose):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(Image.fromarray(self.images[index])), int(self.labels[index])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_structure(model: nn.Module) -> dict:
    return {
        "class": model.__class__.__name__,
        "block_counts": [len(model.layer1), len(model.layer2), len(model.layer3), len(model.layer4)],
        "bottleneck_count": sum(module.__class__.__name__ == "Bottleneck" for module in model.modules()),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "maxpool": model.maxpool.__class__.__name__,
        "conv1": {
            "kernel": list(model.conv1.kernel_size),
            "stride": list(model.conv1.stride),
            "out_channels": model.conv1.out_channels,
        },
    }


def init_model(seed: int) -> tuple[nn.Module, str]:
    seed_everything(seed)
    model = models.resnet50(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    first_parameter = next(model.parameters()).detach().cpu().numpy().tobytes()
    return model, hashlib.sha256(first_parameter).hexdigest()


def loader(images: np.ndarray, labels: np.ndarray, transform: transforms.Compose,
           *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        ArrayDataset(images, labels, transform),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=WORKERS,
        persistent_workers=False,
        prefetch_factor=1,
        generator=generator,
    )


def train_model(images: np.ndarray, labels: np.ndarray, seed: int,
                train_transform: transforms.Compose) -> tuple[nn.Module, dict]:
    model, init_sha = init_model(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    train_loader = loader(images, labels, train_transform, shuffle=True, seed=seed)
    epoch_rows = []
    for epoch in range(EPOCHS):
        correct = 0
        total = 0
        loss_sum = 0.0
        for batch_images, batch_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=USE_CPU_BF16):
                logits = model(batch_images)
                loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch_labels)
            correct += int((logits.argmax(dim=1) == batch_labels).sum())
            total += len(batch_labels)
        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "loss": loss_sum / total,
            "accuracy": correct / total,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        epoch_rows.append(row)
        print(
            f"epoch={epoch + 1:02d}/{EPOCHS} "
            f"loss={row['loss']:.5f} train_acc={row['accuracy']:.4f} "
            f"lr={row['learning_rate']:.6f}",
            flush=True,
        )
    return model, {"initial_parameter_sha256": init_sha, "epochs": epoch_rows}


@torch.inference_mode()
def predict(model: nn.Module, images: np.ndarray, labels: np.ndarray,
            eval_transform: transforms.Compose, seed: int) -> tuple[np.ndarray, float]:
    model.eval()
    predictions = []
    correct = 0
    total = 0
    for batch_images, batch_labels in loader(images, labels, eval_transform, shuffle=False, seed=seed):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=USE_CPU_BF16):
            batch_predictions = model(batch_images).argmax(dim=1)
        predictions.append(batch_predictions.numpy())
        correct += int((batch_predictions == batch_labels).sum())
        total += len(batch_labels)
    return np.concatenate(predictions), correct / total


def corrupt(labels: np.ndarray, ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    corrupted = labels.copy()
    indices = rng.choice(len(labels), size=int(round(ratio * len(labels))), replace=False)
    offsets = rng.integers(1, 10, size=len(indices))
    corrupted[indices] = (corrupted[indices] + offsets) % 10
    return corrupted, np.sort(indices)


def has_u_shape(errors: list[float]) -> bool:
    optimum = int(np.argmin(errors))
    return (
        0 < optimum < len(errors) - 1
        and errors[0] - errors[optimum] >= 1.0
        and errors[-1] - errors[optimum] >= 0.5
    )


def checker_controls() -> dict:
    return {
        "paper_like_passes": has_u_shape([47.7, 45.5, 43.6, 44.8, 45.0]),
        "monotone_rejected": not has_u_shape([47.7, 46.0, 45.0, 44.0, 43.0]),
        "flat_rejected": not has_u_shape([47.7, 47.7, 47.7, 47.7, 47.7]),
    }


def current_git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def cgroup_quota_vcpus() -> float | None:
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if not cpu_max.exists():
        return None
    quota, period = cpu_max.read_text().split()
    if quota == "max":
        return None
    return int(quota) / int(period)


def main() -> int:
    started = perf_counter()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    seed_everything(SEED)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    data_root = ROOT / "data"
    training_data = datasets.CIFAR10(data_root, train=True, download=True)
    test_data = datasets.CIFAR10(data_root, train=False, download=True)
    train_images = np.asarray(training_data.data)
    train_labels = np.asarray(training_data.targets)
    test_images = np.asarray(test_data.data)
    test_labels = np.asarray(test_data.targets)
    permutation = np.random.default_rng(SEED).permutation(len(train_labels))
    subsets = [permutation[index * SAMPLE_SIZE:(index + 1) * SAMPLE_SIZE] for index in range(GENERATIONS + 1)]
    pairwise_overlap = max(
        len(np.intersect1d(subsets[left], subsets[right]))
        for left in range(len(subsets))
        for right in range(left + 1, len(subsets))
    )
    duplicate_control_overlap = len(np.intersect1d(subsets[0], subsets[0]))

    trajectory = []
    teacher: nn.Module | None = None
    initial_hashes = []
    run_subsets = subsets[:1] if CALIBRATION_ONLY else subsets
    for generation, indices in enumerate(run_subsets):
        clean_labels = train_labels[indices]
        if generation == 0:
            fit_labels, corrupt_indices = corrupt(clean_labels, NOISE_RATIO, SEED + 17)
            pseudo_accuracy = None
            corruption_count = len(corrupt_indices)
        else:
            assert teacher is not None
            fit_labels, pseudo_accuracy = predict(
                teacher, train_images[indices], clean_labels, eval_transform, SEED + generation
            )
            corruption_count = None
        print(
            f"generation={generation} n={len(indices)} "
            f"pseudo_accuracy={pseudo_accuracy} corruption_count={corruption_count}",
            flush=True,
        )
        model, training = train_model(
            train_images[indices],
            fit_labels,
            SEED + 1_000 * generation,
            train_transform,
        )
        _, test_accuracy = predict(model, test_images, test_labels, eval_transform, SEED + 10_000 + generation)
        test_error = 100.0 * (1.0 - test_accuracy)
        initial_hashes.append(training["initial_parameter_sha256"])
        trajectory.append({
            "iteration": generation,
            "test_accuracy": test_accuracy,
            "test_error_percent": test_error,
            "pseudo_label_accuracy": pseudo_accuracy,
            "corrupted_labels": corruption_count,
            "initial_parameter_sha256": training["initial_parameter_sha256"],
            "final_train_loss": training["epochs"][-1]["loss"],
            "final_train_accuracy": training["epochs"][-1]["accuracy"],
        })
        print(
            f"generation={generation} test_accuracy={test_accuracy:.4f} "
            f"test_error_percent={test_error:.2f}",
            flush=True,
        )
        teacher = model

    errors = [row["test_error_percent"] for row in trajectory]
    optimum = int(np.argmin(errors))
    controls = checker_controls()
    structure = model_structure(teacher)
    architecture_passed = (
        structure["class"] == "ResNet"
        and structure["block_counts"] == [3, 4, 6, 3]
        and structure["bottleneck_count"] == 16
        and structure["parameters"] == 23_520_842
        and structure["conv1"]["kernel"] == [3, 3]
        and structure["conv1"]["stride"] == [1, 1]
        and structure["maxpool"] == "Identity"
    )
    freshness_passed = pairwise_overlap == 0 and len(set(initial_hashes)) == len(initial_hashes)
    controls_passed = all(controls.values()) and duplicate_control_overlap == SAMPLE_SIZE
    calibration_passed = (
        trajectory[0]["test_accuracy"] >= MIN_CALIBRATION_ACCURACY
        and architecture_passed
        and freshness_passed
        and controls_passed
    )
    result = {
        "claim": "ResNet-50/CIFAR-10 repeated self-distillation exhibits denoising then forgetting",
        "paper_anchor": "Section Real Data Experiments; Figure 6a",
        "mode": "teacher_calibration" if CALIBRATION_ONLY else "full_trajectory",
        "calibration_passed": calibration_passed,
        "minimum_calibration_accuracy": MIN_CALIBRATION_ACCURACY,
        "verdict": "VERIFIED" if has_u_shape(errors) and architecture_passed and freshness_passed and controls_passed else "BLOCKED",
        "protocol": {
            "model": "torchvision ResNet-50 with standard CIFAR 3x3/stride-1 stem and no max-pool",
            "dataset": "CIFAR-10",
            "sample_size_per_iteration": SAMPLE_SIZE,
            "noise_ratio": NOISE_RATIO,
            "iterations": GENERATIONS,
            "epochs_per_model": EPOCHS,
            "batch_size": BATCH_SIZE,
            "data_loader_workers": WORKERS,
            "training_precision": "cpu_bfloat16_autocast" if USE_CPU_BF16 else "float32",
            "optimizer": "AdamW(lr=1e-3,weight_decay=5e-4), cosine schedule",
            "seed": SEED,
            "fresh_disjoint_subsets": True,
            "hard_pseudo_labels": True,
            "students_trained_from_scratch": True,
        },
        "trajectory": trajectory,
        "assessment": {
            "u_shape": has_u_shape(errors),
            "optimal_iteration": optimum,
            "initial_to_min_drop_pp": errors[0] - errors[optimum],
            "min_to_final_rise_pp": errors[-1] - errors[optimum],
            "paper_errors_percent": [47.7, None, 43.6, None, 45.0],
        },
        "audits": {
            "architecture": structure,
            "architecture_passed": architecture_passed,
            "maximum_pairwise_subset_overlap": pairwise_overlap,
            "fresh_initializations": len(set(initial_hashes)) == len(initial_hashes),
            "freshness_passed": freshness_passed,
            "trajectory_checker_controls": controls,
            "duplicate_subset_control_overlap": duplicate_control_overlap,
            "controls_passed": controls_passed,
            "train_data_sha256": hashlib.sha256(train_images.tobytes()).hexdigest(),
        },
        "compute": {
            "requested_flavor": "cpu-upgrade",
            "estimated_useful_cores": 8,
            "documented_vcpus": 8,
            "hardware_reference": "https://huggingface.co/docs/huggingface_hub/guides/jobs",
            "cgroup_quota_vcpus": cgroup_quota_vcpus(),
            "os_cpu_count": os.cpu_count(),
            "affinity_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "cuda_available": torch.cuda.is_available(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "runtime_seconds": perf_counter() - started,
        },
        "git_sha": current_git_sha(),
        "limitations": [
            "The paper does not disclose epochs, optimizer, augmentation, batch size, seed, or stem adaptation.",
            "This calibration uses two non-persistent workers after eight-worker and single-process full runs ended incompletely.",
            "CPU BF16 autocast is a disclosed throughput variant and may change optimization numerics.",
            "This generation-0 calibration cannot verify the trajectory claim.",
            "Only the paper's eta=0.4 headline trajectory is tested in this route.",
        ],
    }
    output = ROOT / "outputs/claim5_resnet.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    csv_output = ROOT / "outputs/claim5_resnet.csv"
    with csv_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trajectory[0]))
        writer.writeheader()
        writer.writerows(trajectory)
    print("CLAIM5_RESNET_JSON_BEGIN")
    print(json.dumps(result, indent=2))
    print("CLAIM5_RESNET_JSON_END")
    print("CLAIM5_RESNET_CSV_BEGIN")
    print(csv_output.read_text(), end="")
    print("CLAIM5_RESNET_CSV_END")
    print("CLAIM5_RESNET_JSON_SHA256=" + hashlib.sha256(output.read_bytes()).hexdigest())
    print("CLAIM5_RESNET_CSV_SHA256=" + hashlib.sha256(csv_output.read_bytes()).hexdigest())
    if CALIBRATION_ONLY:
        return 0 if calibration_passed else 1
    return 0 if result["verdict"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
