"""Visualize GT boxes and P3 PCA before/after the project's trained HBS (SET Fig. 4).

Run from this repository with the training environment::

    python paint_pca.py
    python paint_pca.py --device 0 --model path/to/hbs/best.pt
    python paint_pca.py --baseline-model path/to/no_hbs/best.pt

The default compares the SAME checkpoint before and after HBS, not an independently
trained vanilla model. With --baseline-model, the second panel uses that model's
unmodified features instead. Panels are labeled YOLO26, because these are not FCOS
features. The trained HBS is explicitly called in eval mode using GT masks; normal
YOLO26 inference does not execute HBS. No artificial blur or random HBS is used.

Reference implementation: ../SET/tools/vis/{plot_pca.py,vis_utils.py}. Unlike its
independent PCA fits, we fit one shared PC1 basis and color scale to each pair, so
colors are comparable. PCA is a feature projection, not a detection confidence map.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "yolo26-pca-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "yolo26-pca-cache"))

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = (
    ROOT / "runs/detect/runs/competition25/yolo26m-add-mvrsd-shiprs-deldup-fsc-v5-all-adaptive/weights/best.pt"
)
DEFAULT_IMAGES = Path("/mnt/shared_data/wangzijian/datasets/object_detection/new_dataset_deldup_fsc_v5.pt/images")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_labels(path: Path) -> np.ndarray:
    """Read detection labels as class,cx,cy,w,h with normalized coordinates."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing GT labels: {path}")
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{index}: expected 5 YOLO detection label fields")
        row = np.asarray(fields, dtype=np.float32)
        if (
            not np.isfinite(row).all()
            or row[0] < 0
            or row[0] != int(row[0])
            or np.any(row[1:] < 0)
            or np.any(row[1:] > 1)
            or np.any(row[3:] == 0)
        ):
            raise ValueError(f"{path}:{index}: invalid normalized detection label")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def select_samples(images: Path, labels: Path, count: int, requested: list[str] | None) -> list[tuple]:
    """Choose the most densely annotated readable images, with stable tie breaking."""
    candidates = []
    if requested:
        paths = [Path(name) if Path(name).is_absolute() else images / name for name in requested]
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError("--images must contain distinct samples")
    else:
        paths = sorted(path for path in images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    for path in paths:
        relative = path.relative_to(images)
        label_path = labels / relative.with_suffix(".txt")
        if not label_path.is_file() and not requested:
            continue
        gt = read_labels(label_path)
        if len(gt):
            candidates.append((path, label_path, gt))
    if not requested:
        candidates.sort(key=lambda item: (-len(item[2]), str(item[0])))
    selected = []
    for path, label_path, gt in candidates:
        image = cv2.imread(str(path))
        if image is None:
            if requested:
                raise ValueError(f"Cannot decode {path}")
            continue
        selected.append((path, label_path, gt, image))
        if not requested and len(selected) == count:
            break
    expected = len(requested) if requested else count
    if len(selected) != expected:
        raise ValueError(f"Requested {expected} annotated images, found {len(selected)}")
    return selected


def prepare_sample(image: np.ndarray, labels: np.ndarray, imgsz: int, device: torch.device) -> tuple:
    """Use YOLO's exact letterbox geometry for both image and normalized GT boxes."""
    letterbox = LetterBox(new_shape=(imgsz, imgsz), auto=False)
    params = letterbox.get_params({"img": image})
    padded = letterbox(image=image)
    height, width = image.shape[:2]
    boxes = labels[:, 1:].copy()
    boxes *= np.asarray([width, height, width, height], dtype=np.float32)
    boxes *= np.asarray([*params["ratio"], *params["ratio"]], dtype=np.float32)
    boxes[:, :2] += (params["left"], params["top"])
    boxes /= imgsz
    tensor = torch.from_numpy(np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1)))
    tensor = tensor.to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0
    batch = {
        "bboxes": torch.from_numpy(boxes).to(device),
        "batch_idx": torch.zeros(len(boxes), dtype=torch.long, device=device),
    }
    return tensor, batch, params


class _FeaturesCaptured(Exception):
    """Stop the forward pass at Detect, before running unused prediction towers."""


@torch.inference_mode()
def extract_features(model: torch.nn.Module, image: torch.Tensor) -> list[torch.Tensor]:
    """Capture the actual P3/P4/P5 inputs to Detect without fusing or modifying weights."""
    captured = []

    def capture(_module, inputs):
        captured.extend(feature.detach() for feature in inputs[0])
        raise _FeaturesCaptured

    hook = model.model[-1].register_forward_pre_hook(capture)
    try:
        try:
            model(image)
        except _FeaturesCaptured:
            pass
    finally:
        hook.remove()
    if not captured:
        raise RuntimeError("Could not capture Detect input features")
    return captured


def shared_pca(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit deterministic joint PC1 to CxHxW features; use one basis, sign, and range."""
    if before.shape != after.shape or before.ndim != 3:
        raise ValueError(f"PCA requires matching CxHxW features: {before.shape} vs {after.shape}")
    channels, height, width = before.shape
    values = np.concatenate([before.reshape(channels, -1).T, after.reshape(channels, -1).T])
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Features contain NaN or infinity")
    mean = values.mean(axis=0)
    centered = values - mean
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / max(len(values) - 1, 1))
    component = eigenvectors[:, -1]
    scores = centered @ component
    # Orient PC1 toward positive mean channel activation; resolve zero correlation deterministically.
    alignment = float(scores @ centered.mean(axis=1))
    if alignment < 0 or (alignment == 0 and component[np.argmax(np.abs(component))] < 0):
        component = -component
        scores = -scores
    low, high = float(scores.min()), float(scores.max())
    if high <= low:
        high = low + 1.0
    maps = scores.reshape(2, height, width).astype(np.float32)
    return (
        maps[0],
        maps[1],
        {
            "explained_variance_ratio": float(max(eigenvalues[-1], 0) / max(eigenvalues.clip(0).sum(), 1e-30)),
            "vmin": low,
            "vmax": high,
            "component": component.tolist(),
            "mean": mean.tolist(),
            "method": "joint PC1; shared basis, sign and full min/max color scale; Blues colormap",
        },
    )


def align_map(feature_map: np.ndarray, params: dict, shape: tuple[int, int], imgsz: int) -> np.ndarray:
    """Upsample the feature grid, remove letterbox padding, then align to the original image."""
    padded = cv2.resize(feature_map, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    left, top = params["left"], params["top"]
    width, height = params["new_unpad"]
    content = padded[top : top + height, left : left + width]
    return cv2.resize(content, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def save_panel(path: Path, image: np.ndarray, dpi: int, **kwargs) -> None:
    """Save a panel without a title or footer; PCA pairs share the same color limits."""
    height, width = image.shape[:2]
    figure = plt.figure(figsize=(7.6, 6.4 * height / width + 0.2), dpi=dpi)
    axis = figure.add_axes((0.035, 0.02, 0.83, 0.96))
    artist = axis.imshow(image, **kwargs.get("display", {}))
    for row in kwargs.get("labels", []):
        cx, cy, bw, bh = row[1:] * np.asarray([width, height, width, height])
        axis.add_patch(Rectangle((cx - bw / 2, cy - bh / 2), bw, bh, fill=False, edgecolor="lime", linewidth=0.65))
    axis.set_axis_off()
    if image.ndim == 2:
        color_axis = figure.add_axes((0.89, 0.12, 0.023, 0.68))
        figure.colorbar(artist, cax=color_axis).set_label("PC1 score", fontsize=9)
        color_axis.tick_params(labelsize=8)
    figure.savefig(path, dpi=dpi, facecolor="white")
    plt.close(figure)


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    """Load an existing local checkpoint, avoiding automatic downloads or HBS initialization."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}; specify --model/--baseline-model")
    return YOLO(str(path)).model.float().to(device).eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained checkpoint containing HBS weights")
    parser.add_argument("--baseline-model", type=Path, help="Optional independently trained no-HBS checkpoint")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--label-dir", type=Path, help="Default: sibling labels directory")
    parser.add_argument("--images", nargs="+", help="Explicit image paths/names instead of automatic dense selection")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--level", type=int, default=0, help="Detect input level: 0=P3, 1=P4, 2=P5")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, cuda:0, ...")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--output", type=Path, default=ROOT / "pca_image_result")
    args = parser.parse_args()
    if args.count < 1 or args.level < 0 or args.imgsz < 32 or args.imgsz % 32 or args.threads < 1 or args.dpi < 1:
        parser.error("count/threads/dpi must be positive; level >= 0; imgsz must be a positive multiple of 32")
    return args


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    device_name = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(f"cuda:{device_name}" if device_name.isdigit() else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    images = args.image_dir.resolve()
    labels = (args.label_dir or images.parent / "labels").resolve()
    samples = select_samples(images, labels, args.count, args.images)
    print(f"Device: {device}; selected GT counts: {[len(item[2]) for item in samples]}", flush=True)
    model = load_model(args.model, device)
    head = model.model[-1]
    if not getattr(head, "hbs_enabled", False) or getattr(head, "hbs", None) is None:
        raise RuntimeError("Checkpoint has no trained HBS; use a checkpoint trained with hbs=True")
    if args.level >= head.nl or (args.level != 0 and not getattr(head, "hbs_all_levels", False)):
        raise ValueError(f"HBS is not enabled on level {args.level} in this checkpoint")
    baseline = load_model(args.baseline_model, device) if args.baseline_model else None
    if baseline is not None and getattr(baseline.model[-1], "hbs_enabled", False):
        raise ValueError("--baseline-model must be a no-HBS checkpoint to be labeled an independent baseline")
    stride = int(head.stride[args.level])
    if stride < 1 or stride & (stride - 1):
        raise ValueError(f"Expected a power-of-two detection stride, got {stride}")
    level_name = f"P{stride.bit_length() - 1}"
    comparison = "independent_baseline_vs_hbs" if baseline is not None else "same_checkpoint_before_vs_after_hbs"
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": str(args.model.resolve()),
        "baseline_model": str(args.baseline_model.resolve()) if baseline is not None else None,
        "model_training_data": model.args.get("data"),
        "baseline_training_data": baseline.args.get("data") if baseline is not None else None,
        "comparison": comparison,
        "device": str(device),
        "imgsz": args.imgsz,
        "feature_level": level_name,
        "detect_input_layers": head.f,
        "hbs_all_levels": head.hbs_all_levels,
        "hbs_kernel_sizes": list(head.hbs_kernel_sizes),
        "notes": "YOLO26 features, not FCOS; GT-assisted visualization only; HBS is not used in normal inference.",
        "samples": [],
    }
    for index, (image_path, label_path, gt, image) in enumerate(samples, 1):
        tensor, batch, params = prepare_sample(image, gt, args.imgsz, device)
        features = extract_features(model, tensor)
        enhanced = head.hbs_features(features, batch)
        original, after = features[args.level], enhanced[args.level]
        foreground = (
            head.hbs[args.level].foreground_mask(original, batch)
            if isinstance(head.hbs, torch.nn.ModuleList)
            else head.hbs.foreground_mask(original, batch)
        )
        foreground_error = float(((original - after) * foreground).abs().max())
        if foreground_error != 0.0:
            raise RuntimeError(f"HBS unexpectedly modified foreground features: max error {foreground_error}")
        before = extract_features(baseline, tensor)[args.level] if baseline is not None else original
        if baseline is not None and float(baseline.model[-1].stride[args.level]) != stride:
            raise ValueError("Baseline and HBS detection strides differ at the requested level")
        before_map, after_map, pca = shared_pca(before[0].cpu().numpy(), after[0].cpu().numpy())
        before_map = align_map(before_map, params, image.shape[:2], args.imgsz)
        after_map = align_map(after_map, params, image.shape[:2], args.imgsz)
        stem = f"sample{index:02d}_{image_path.stem}"
        paths = [
            args.output / f"{stem}_{suffix}.png" for suffix in ("01_input_gt", "02_pca_before_hbs", "03_pca_with_hbs")
        ]
        save_panel(paths[0], cv2.cvtColor(image, cv2.COLOR_BGR2RGB), args.dpi, labels=gt)
        display = {"cmap": "Blues", "vmin": pca["vmin"], "vmax": pca["vmax"], "interpolation": "nearest"}
        save_panel(paths[1], before_map, args.dpi, display=display)
        save_panel(paths[2], after_map, args.dpi, display=display)
        metadata["samples"].append(
            {
                "image": str(image_path),
                "labels": str(label_path),
                "gt_count": len(gt),
                "class_counts": {
                    str(int(cls)): int(count) for cls, count in zip(*np.unique(gt[:, 0], return_counts=True))
                },
                "feature_shape": list(original.shape),
                "foreground_max_abs_error": foreground_error,
                "hbs_mean_abs_change": float((original - after).abs().mean()),
                "pca": pca,
                "outputs": [str(path.resolve()) for path in paths],
            }
        )
        print(
            f"[{index}/{len(samples)}] {image_path.name}: {len(gt)} GT, {level_name} {list(original.shape)}, "
            f"PC1 variance {pca['explained_variance_ratio']:.2%}; saved 3 PNGs",
            flush=True,
        )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    (args.output / "README.txt").write_text(
        "参考 SET 论文图4，绘制当前项目 YOLO26 的特征，不是 FCOS。\n"
        "01_input_gt：原图及绿色真实标注框。\n"
        "02_pca_before_hbs：默认是同一 HBS 训练权重的处理前特征，不是独立 Vanilla 模型。\n"
        "03_pca_with_hbs：手动调用训练好的 HBS，以真实框保护前景后得到的特征。\n"
        "只有显式指定 --baseline-model 时，第二张图才来自独立基线权重。\n"
        "当前未找到与全层 HBS 权重使用相同数据集的独立无 HBS 基线，故默认绘制同一权重的前后对比。\n"
        "每个样本的两张 PCA 图使用共同拟合的第一主成分和统一色阶，深蓝对应更高 PC1 投影值；"
        "颜色不是检测置信度，也不能单凭色深判断检测性能。不同样本的 PCA 独立拟合。\n"
        "PCA 网格经双线性插值、去除 letterbox 填充后与原图对齐，两张图采用相同处理。\n"
        "模型保持 eval 模式，不更新 BN；正常推理不调用 HBS。"
        "权重、样本来源、PCA 参数和前景保持检查见 metadata.json。\n",
        encoding="utf-8",
    )
    print(f"Done: {len(samples) * 3} PNGs in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
