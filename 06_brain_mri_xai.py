"""Train and explain a four-class brain MRI classifier with LRP and Grad-CAM.

Dataset layout (case-sensitive):
    data/brain_mri/Training/<class>/*.jpg
    data/brain_mri/Testing/<class>/*.jpg

Examples:
    python 06_brain_mri_xai.py run --epochs 8
    python 06_brain_mri_xai.py explain --checkpoint outputs/brain_mri_xai/best_model.pt

The script is an educational research prototype, not a clinical diagnostic tool.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from torchvision.models import VGG16_Weights


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "brain_mri"
OUTPUT_ROOT = ROOT / "outputs" / "brain_mri_xai"
IMAGE_SIZE = 224
EXPECTED_CLASSES = {"glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"}
SEED = 2026


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    weights = VGG16_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def validate_dataset_layout() -> list[str]:
    train_dir, test_dir = DATA_ROOT / "Training", DATA_ROOT / "Testing"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected Training and Testing folders under {DATA_ROOT}; "
            "folder capitalization matters on Linux."
        )
    train_classes = {p.name for p in train_dir.iterdir() if p.is_dir()}
    test_classes = {p.name for p in test_dir.iterdir() if p.is_dir()}
    if train_classes != EXPECTED_CLASSES or test_classes != EXPECTED_CLASSES:
        raise ValueError(
            "Expected the same four class folders in Training and Testing. "
            f"Training={sorted(train_classes)}, Testing={sorted(test_classes)}"
        )
    return sorted(train_classes)


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = VGG16_Weights.DEFAULT if pretrained else None
    model = models.vgg16(weights=weights)
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    # Keep the ImageNet feature extractor and adapt the last two classifier layers.
    for parameter in model.parameters():
        parameter.requires_grad = False
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    for parameter in model.classifier[3].parameters():
        parameter.requires_grad = True
    for parameter in model.classifier[6].parameters():
        parameter.requires_grad = True
    return model


def make_loaders(batch_size: int, workers: int) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    classes = validate_dataset_layout()
    train_transform, eval_transform = make_transforms()
    full_train = datasets.ImageFolder(DATA_ROOT / "Training", transform=train_transform)
    # A second view of the same training files avoids stochastic augmentation in validation.
    full_eval = datasets.ImageFolder(DATA_ROOT / "Training", transform=eval_transform)
    test_set = datasets.ImageFolder(DATA_ROOT / "Testing", transform=eval_transform)
    if full_train.class_to_idx != test_set.class_to_idx:
        raise ValueError("Training and Testing class-to-index mappings differ.")

    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(
        full_train, [0.85, 0.15], generator=generator
    )
    # Validation uses deterministic transforms while preserving the same split indices.
    val_subset.dataset = full_eval
    common = {"num_workers": workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader, classes


def train_model(args: argparse.Namespace) -> Path:
    seed_everything()
    device = get_device(args.device)
    train_loader, val_loader, _, classes = make_loaders(args.batch_size, args.workers)
    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.learning_rate
    )
    criterion = nn.CrossEntropyLoss()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUT_ROOT / "best_model.pt"
    best_val_accuracy = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_count = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_count += labels.size(0)

        model.eval()
        val_correct, val_count, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss_sum += criterion(logits, labels).item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_count += labels.size(0)

        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "train_accuracy": train_correct / train_count,
            "validation_loss": val_loss_sum / val_count,
            "validation_accuracy": val_correct / val_count,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train loss={row['train_loss']:.4f}, acc={row['train_accuracy']:.3f}; "
            f"validation loss={row['validation_loss']:.4f}, "
            f"acc={row['validation_accuracy']:.3f}"
        )
        if row["validation_accuracy"] > best_val_accuracy:
            best_val_accuracy = row["validation_accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "seed": SEED,
                    "best_validation_accuracy": best_val_accuracy,
                },
                checkpoint_path,
            )

    (OUTPUT_ROOT / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Saved best checkpoint to {checkpoint_path}")
    return checkpoint_path


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, list[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, classes


def lrp(model: nn.Module, image: torch.Tensor, class_index: int, epsilon: float = 1e-6) -> torch.Tensor:
    """Epsilon-LRP for VGG16, returning signed relevance in input pixel space.

    Relevance is propagated with R_i = a_i * d(sum(z_j * R_j / (z_j + eps)))/da_i.
    This implementation is intentionally explicit for teaching and auditability.
    """
    vgg = model
    layers: list[nn.Module] = (
        list(vgg.features)
        + [vgg.avgpool, nn.Flatten(start_dim=1)]
        + list(vgg.classifier)
    )
    with torch.enable_grad():
        activations = [image.detach()]
        for layer in layers:
            activations.append(layer(activations[-1]))
        logits = activations[-1]
        relevance = torch.zeros_like(logits)
        relevance[0, class_index] = logits[0, class_index]

        for index in reversed(range(len(layers))):
            layer = layers[index]
            activation = activations[index].detach().requires_grad_(True)
            # Positive-weight emphasis is applied only in the first layers; elsewhere
            # use the epsilon rule to reduce unstable division around zero.
            rule_layer = copy.deepcopy(layer)
            if index < 16 and isinstance(rule_layer, (nn.Conv2d, nn.Linear)):
                with torch.no_grad():
                    rule_layer.weight.copy_(
                        rule_layer.weight + 0.25 * rule_layer.weight.clamp(min=0)
                    )
            z = rule_layer(activation)
            stabilizer = epsilon * torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
            scale = relevance / (z + stabilizer)
            gradient = torch.autograd.grad(z, activation, grad_outputs=scale)[0]
            relevance = (activation * gradient).detach()
    return relevance


def grad_cam(model: nn.Module, image: torch.Tensor, class_index: int) -> torch.Tensor:
    """Grad-CAM for the final convolutional feature map of VGG16."""
    activation: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    target_layer = next(
        module for module in reversed(model.features) if isinstance(module, nn.Conv2d)
    )

    def capture_activation(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        activation["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        image = image.detach().requires_grad_(True)
        logits = model(image)
        logits[0, class_index].backward()
    handle.remove()
    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation["value"]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=image.shape[-2:], mode="bilinear", align_corners=False
    )
    cam = cam[0, 0]
    return cam / cam.max().clamp_min(1e-8)


def denormalize(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=image.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=image.device)[:, None, None]
    rgb = (image.detach() * std + mean).clamp(0, 1)
    return rgb.permute(1, 2, 0).cpu().numpy()


def positive_lrp_map(relevance: torch.Tensor) -> np.ndarray:
    heat = torch.relu(relevance[0]).sum(dim=0).detach().cpu().numpy()
    scale = np.quantile(heat, 0.99)
    return np.clip(heat / max(float(scale), 1e-8), 0, 1)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def explain_dataset(
    model: nn.Module,
    classes: list[str],
    device: torch.device,
    count: int,
    batch_size: int,
) -> dict[str, object]:
    _, eval_transform = make_transforms()
    test_set = datasets.ImageFolder(DATA_ROOT / "Testing", transform=eval_transform)
    if test_set.class_to_idx != {name: i for i, name in enumerate(classes)}:
        raise ValueError("Checkpoint classes do not match Testing folder classes.")
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    y_true: list[int] = []
    y_pred: list[int] = []
    y_confidence: list[float] = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            probabilities = model(images.to(device)).softmax(dim=1).cpu()
            confidence, prediction = probabilities.max(dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(prediction.tolist())
            y_confidence.extend(confidence.tolist())

    # The supplied archive contains exact duplicate JPG bytes within and across
    # the official splits. Keep the official score, and separately evaluate one
    # copy of each test image whose hash does not occur anywhere in Training.
    training_set = datasets.ImageFolder(DATA_ROOT / "Training")
    training_hashes = {file_sha256(path) for path, _ in training_set.samples}
    test_hashes = [file_sha256(path) for path, _ in test_set.samples]
    seen_test_hashes: set[str] = set()
    independent_indices: list[int] = []
    test_hashes_seen_in_training: set[str] = set()
    for index, digest in enumerate(test_hashes):
        if digest in training_hashes:
            test_hashes_seen_in_training.add(digest)
        elif digest not in seen_test_hashes:
            independent_indices.append(index)
            seen_test_hashes.add(digest)

    independent_true = [y_true[i] for i in independent_indices]
    independent_pred = [y_pred[i] for i in independent_indices]
    independent_matrix = confusion_matrix(
        independent_true, independent_pred, labels=list(range(len(classes)))
    )
    independent_report = classification_report(
        independent_true, independent_pred, labels=list(range(len(classes))),
        target_names=classes, zero_division=0, digits=4,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    report_text = classification_report(
        y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
        zero_division=0, digits=4,
    )
    metrics: dict[str, object] = {
        "test_count": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "classes": classes,
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
        "classification_report": report_text,
        "duplicate_audit": {
            "training_image_files": len(training_set.samples),
            "training_unique_sha256": len(training_hashes),
            "testing_image_files": len(test_set.samples),
            "testing_unique_sha256": len(set(test_hashes)),
            "unique_sha256_groups_shared_between_splits": len(test_hashes_seen_in_training),
            "test_files_matching_training_by_sha256": sum(
                digest in training_hashes for digest in test_hashes
            ),
            "deduplicated_test_only_images": len(independent_indices),
        },
        "deduplicated_test_only_subset": {
            "test_indices": independent_indices,
            "test_count": len(independent_indices),
            "accuracy": accuracy_score(independent_true, independent_pred),
            "confusion_matrix_rows_true_columns_predicted": independent_matrix.tolist(),
            "classification_report": independent_report,
        },
    }
    plot_confusion_matrices(
        classes,
        matrix,
        independent_matrix,
        OUTPUT_ROOT / "confusion_matrices.png",
    )
    with (OUTPUT_ROOT / "test_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)

    # Explain at least one correct and one incorrect case where available, then fill
    # remaining slots with a deterministic spread through the test set.
    correct_indices = [i for i in independent_indices if y_true[i] == y_pred[i]]
    wrong_indices = [i for i in independent_indices if y_true[i] != y_pred[i]]
    missed_tumor_indices = [
        i for i in independent_indices if y_true[i] != classes.index("no_tumor")
        and y_pred[i] == classes.index("no_tumor")
    ]
    chosen: list[int] = []
    if correct_indices:
        chosen.append(correct_indices[0])
    if missed_tumor_indices:
        chosen.append(missed_tumor_indices[0])
    elif wrong_indices:
        chosen.append(wrong_indices[0])
    for candidate_position in np.linspace(
        0, len(independent_indices) - 1,
        num=min(count, len(independent_indices)), dtype=int,
    ):
        candidate = independent_indices[int(candidate_position)]
        if candidate not in chosen:
            chosen.append(candidate)
        if len(chosen) >= count:
            break

    examples: list[dict[str, object]] = []
    for sample_index in chosen:
        image, true_index = test_set[sample_index]
        image_batch = image.unsqueeze(0).to(device)
        predicted_index = y_pred[sample_index]
        confidence = y_confidence[sample_index]
        relevance = lrp(model, image_batch, predicted_index)
        lrp_map = positive_lrp_map(relevance)
        cam_map = grad_cam(model, image_batch, predicted_index).detach().cpu().numpy()
        lrp_flat, cam_flat = lrp_map.ravel(), cam_map.ravel()
        correlation = (
            float(np.corrcoef(lrp_flat, cam_flat)[0, 1])
            if np.std(lrp_flat) > 1e-12 and np.std(cam_flat) > 1e-12
            else 0.0
        )
        lrp_top = (lrp_flat > 0) & (lrp_flat >= np.quantile(lrp_flat, 0.90))
        cam_top = (cam_flat > 0) & (cam_flat >= np.quantile(cam_flat, 0.90))
        union = np.logical_or(lrp_top, cam_top).sum()
        top_decile_iou = float(np.logical_and(lrp_top, cam_top).sum() / max(union, 1))
        original = denormalize(image_batch[0])

        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        axes[0].imshow(original)
        axes[0].set_title("MRI input")
        axes[1].imshow(original)
        lrp_overlay = axes[1].imshow(
            lrp_map, cmap="seismic", alpha=0.55, vmin=0, vmax=1
        )
        axes[1].set_title("LRP positive relevance")
        axes[2].imshow(original)
        cam_overlay = axes[2].imshow(
            cam_map, cmap="jet", alpha=0.45, vmin=0, vmax=1
        )
        axes[2].set_title("Grad-CAM")
        for axis in axes:
            axis.axis("off")
        fig.colorbar(lrp_overlay, ax=axes[1], fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
        fig.colorbar(cam_overlay, ax=axes[2], fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
        fig.suptitle(
            f"True: {classes[true_index]} | Predicted: {classes[predicted_index]} "
            f"({confidence:.1%})",
            fontsize=11,
        )
        filename = f"case_{sample_index:04d}_{classes[predicted_index]}.png"
        fig.savefig(OUTPUT_ROOT / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        examples.append(
            {
                "test_index": sample_index,
                "true_class": classes[true_index],
                "predicted_class": classes[predicted_index],
                "confidence": confidence,
                "correct": true_index == predicted_index,
                "lrp_gradcam_spatial_correlation": correlation,
                "top_decile_overlap_iou": top_decile_iou,
                "figure": filename,
            }
        )

    metrics["examples"] = examples
    with (OUTPUT_ROOT / "test_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
    write_results_summary(metrics, report_text, independent_report)
    print(f"Test accuracy: {metrics['accuracy']:.4f} ({len(y_true)} images)")
    print(report_text)
    print(
        "Deduplicated test-only accuracy: "
        f"{metrics['deduplicated_test_only_subset']['accuracy']:.4f} "
        f"({len(independent_indices)} unique images)"
    )
    print(independent_report)
    print(f"Metrics and explanation figures saved under {OUTPUT_ROOT}")
    return metrics


def write_results_summary(
    metrics: dict[str, object], report_text: str, independent_report: str
) -> None:
    examples = metrics.get("examples", [])
    lines: Iterable[str] = [
        "# Brain MRI model results",
        "",
        "Generated by `06_brain_mri_xai.py`; these values come from this run.",
        "",
        f"- Test images: {metrics['test_count']}",
        f"- Overall accuracy: {metrics['accuracy']:.4f}",
        "- Confusion matrix (rows = true class, columns = predicted class; class order below):",
        f"  `{metrics['classes']}`",
        f"  `{metrics['confusion_matrix_rows_true_columns_predicted']}`",
        "",
        "## Per-class metrics",
        "",
        "```text",
        report_text.rstrip(),
        "```",
        "",
        "## Exact-duplicate audit and test-only subset",
        "",
        f"- Training: {metrics['duplicate_audit']['training_image_files']} files, "
        f"{metrics['duplicate_audit']['training_unique_sha256']} unique SHA-256 hashes.",
        f"- Testing: {metrics['duplicate_audit']['testing_image_files']} files, "
        f"{metrics['duplicate_audit']['testing_unique_sha256']} unique SHA-256 hashes.",
        f"- Unique image hashes shared by Training and Testing: "
        f"{metrics['duplicate_audit']['unique_sha256_groups_shared_between_splits']}.",
        f"- Test files with an exact SHA-256 match in Training: "
        f"{metrics['duplicate_audit']['test_files_matching_training_by_sha256']}.",
        f"- Test-only subset after excluding every training match and duplicate test copy: "
        f"{metrics['deduplicated_test_only_subset']['test_count']} images; accuracy "
        f"{metrics['deduplicated_test_only_subset']['accuracy']:.4f}.",
        "- Confusion matrix (rows = true class, columns = predicted class; same class order):",
        f"  `{metrics['deduplicated_test_only_subset']['confusion_matrix_rows_true_columns_predicted']}`",
        "",
        "```text",
        independent_report.rstrip(),
        "```",
        "",
        "## Explained examples",
        "",
        "| Test index | True class | Predicted class | Softmax score | Correct | Map corr. | Top 10% overlap | Figure |",
        "|---:|---|---|---:|:---:|---:|---:|---|",
    ]
    for example in examples:
        lines.append(
            f"| {example['test_index']} | {example['true_class']} | "
            f"{example['predicted_class']} | {example['confidence']:.3f} | "
            f"{'Yes' if example['correct'] else 'No'} | "
            f"{example['lrp_gradcam_spatial_correlation']:.3f} | "
            f"{example['top_decile_overlap_iou']:.3f} | "
            f"![LRP and Grad-CAM](./{example['figure']}) |"
        )
    lines.extend(
        [
            "",
            "> Softmax scores are model scores, not calibrated probabilities of disease. "
            "These outputs are educational and must not guide patient care. The official "
            "test result is affected by exact duplicates across the provided splits; use "
            "the deduplicated test-only subset for a less leakage-prone image-level estimate. "
            "Patient-level independence cannot be checked because subject identifiers are absent.",
            "",
        ]
    )
    (OUTPUT_ROOT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def plot_confusion_matrices(
    classes: list[str],
    official: np.ndarray,
    deduplicated: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    matrices = [official, deduplicated]
    titles = ["Official Testing folder (n=394)", "Deduplicated test-only subset"]
    for axis, matrix, title in zip(axes, matrices, titles):
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(title)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axis.text(
                    col, row, str(matrix[row, col]),
                    ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "black",
                    fontsize=9,
                )
    fig.colorbar(image, ax=axes, shrink=0.82, label="Image count")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "explain", "run"))
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT_ROOT / "best_model.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights")
    parser.add_argument("--explain-count", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.explain_count < 1:
        parser.error("epochs, batch-size, and explain-count must be positive")

    seed_everything()
    device = get_device(args.device)
    print(f"Device: {device}")
    checkpoint_path = args.checkpoint
    if args.command in {"train", "run"}:
        checkpoint_path = train_model(args)
    if args.command in {"explain", "run"}:
        if not checkpoint_path.is_file():
            parser.error(f"Checkpoint not found: {checkpoint_path}. Run the train command first.")
        model, classes = load_model(checkpoint_path, device)
        explain_dataset(model, classes, device, args.explain_count, args.batch_size)


if __name__ == "__main__":
    main()
