"""Visualize attention from a trained TA-LSTTN absorbance model.

主要适配：
- 使用 253 个 Wave_* 吸光度特征和红、黄、蓝三个目标。
- 直接导入 TA_LSTTN，不再复制旧模型结构。
- 自动读取 ta_lsttn_config.pkl 和各折 checkpoint。
- 可视化三个目标的目标查询注意力。
- 输出每层 Transformer 的平均多头注意力图及完整 .npy 权重。
- 支持 --device auto/cpu/cuda、折数和多个测试样本。
- 预测值会还原到原始 mg/L 单位。
运行示例：
cd "/home/shibin/VIS_Wood Dye_main"
python figure/TA_LSTTN_visualize_attention_v4.py \
  --fold 1 \
  --sample-indices 0 1 2 \
  --device auto


The VIS absorbance CSV contains 253 ``Wave_*`` columns followed by the three
targets ``Red_mg_L``, ``Yellow_mg_L`` and ``Blue_mg_L``.  This script uses the
same group-aware ``load_data`` routine as training, so the selected sample is
always taken from the requested outer test fold.  No training is performed.

Examples
--------
From the project root::

    python figure/TA_LSTTN_visualize_attention_v4.py \
        --fold 1 --sample-indices 0 1 2

The default checkpoint is ``experiments/models/ta_lsttn_fold_1.pth`` and
figures are written below ``figure/results/ta_lsttn_attention``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Resolve the project root before importing the model modules.  This keeps the
# figure copy runnable both from the project root and via an absolute path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

try:  # direct execution: experiments/ has just been added to sys.path
    from TA_LSTTN import TA_LSTTN
    from lsttn_regression import _resolve_device
    from utils import DEFAULT_CSV_PATH, TARGET_NAMES, load_data
except ModuleNotFoundError:  # package execution
    from experiments.TA_LSTTN import TA_LSTTN
    from experiments.lsttn_regression import _resolve_device
    from experiments.utils import DEFAULT_CSV_PATH, TARGET_NAMES, load_data


DEFAULT_MODEL_DIR = PROJECT_ROOT / "experiments" / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "figure" / "results" / "ta_lsttn_attention"
DEFAULT_CONFIG_NAME = "ta_lsttn_config.pkl"

# Keep the plot colors tied to the physical dye names rather than Matplotlib's
# cycle, so the same colors are used in every sample and fold.
TARGET_COLORS = {
    "Red_mg_L": "#d62728",
    "Yellow_mg_L": "#e6b800",
    "Blue_mg_L": "#1f77b4",
}
TARGET_DISPLAY_NAMES = {
    "Red_mg_L": "Red",
    "Yellow_mg_L": "Yellow",
    "Blue_mg_L": "Blue",
}
TITLE_FONTSIZE = 12
FIGURE_DPI = 600


def _save_figure(fig: plt.Figure, output_stem: Path) -> None:
    """Save a figure as SVG and 600 dpi TIFF/JPG raster files."""
    for extension in ("svg", "tif", "jpg"):
        fig.savefig(
            output_stem.with_suffix(f".{extension}"),
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )


def _load_config(model_dir: Path) -> dict[str, object]:
    """Load the training configuration when available.

    Checkpoints contain parameters but not the constructor settings, so using
    the saved config avoids silently constructing a different TA-LSTTN.
    """
    config_path = model_dir / DEFAULT_CONFIG_NAME
    if not config_path.is_file():
        return {}
    try:
        import joblib

        config = joblib.load(config_path)
    except Exception as exc:  # pragma: no cover - only malformed optional files
        print(f"Warning: could not read {config_path}: {exc}")
        return {}
    return config if isinstance(config, dict) else {}


def _numeric_wavelengths(spectrum_columns: Iterable[str]) -> np.ndarray:
    """Extract wavelength numbers from names such as ``Wave_400.0nm``."""
    values: list[float] = []
    for column in spectrum_columns:
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(column))
        values.append(float(match.group(1)) if match else float(len(values)))
    return np.asarray(values, dtype=float)


def _token_wavelengths(spectrum_columns: list[str], patch_size: int, n_tokens: int) -> np.ndarray:
    """Return the wavelength at the centre of each (possibly padded) patch."""
    wavelengths = _numeric_wavelengths(spectrum_columns)
    centres = []
    for token in range(n_tokens):
        start = token * patch_size
        stop = min(start + patch_size, len(wavelengths))
        if start >= len(wavelengths):
            centres.append(wavelengths[-1])
        else:
            centres.append(float(wavelengths[start:stop].mean()))
    return np.asarray(centres)


def _capture_attention(
    model: TA_LSTTN,
    features: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Run one sample and collect TA target and Transformer attention.

    ``TransformerEncoderLayer`` calls ``MultiheadAttention`` with
    ``need_weights=False`` internally.  Lightweight pre-hooks record each
    layer's query input; attention is then recomputed with weights enabled,
    using exactly the trained layer parameters.
    """
    layer_inputs: list[torch.Tensor | None] = [None] * len(model.transformer_encoder.layers)
    hooks = []
    for index, layer in enumerate(model.transformer_encoder.layers):
        def save_input(module, inputs, index=index):  # noqa: ANN001
            layer_inputs[index] = inputs[0].detach()

        hooks.append(layer.self_attn.register_forward_pre_hook(save_input))

    try:
        prediction = model(features)
        target_attention = model.target_attention_weights
        if target_attention is None:
            raise RuntimeError("TA-LSTTN did not expose target_attention_weights")
        transformer_attention: list[torch.Tensor] = []
        with torch.no_grad():
            for index, layer in enumerate(model.transformer_encoder.layers):
                layer_input = layer_inputs[index]
                if layer_input is None:  # pragma: no cover - defensive check
                    continue
                _, weights = layer.self_attn(
                    layer_input,
                    layer_input,
                    layer_input,
                    need_weights=True,
                    average_attn_weights=False,
                )
                transformer_attention.append(weights.detach())
    finally:
        for hook in hooks:
            hook.remove()
    return prediction.detach(), transformer_attention, target_attention.detach()


def _save_heatmap(
    matrix: np.ndarray,
    output_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    x_ticks: np.ndarray | None = None,
    y_ticks: list[str] | None = None,
    figsize: tuple[float, float] = (9, 6),
    dpi: int = FIGURE_DPI,
) -> None:
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Attention weight")
    ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if x_ticks is not None:
        positions = np.arange(len(x_ticks))
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{value:.0f}" for value in x_ticks], rotation=45, ha="right")
    if y_ticks is not None:
        ax.set_yticks(np.arange(len(y_ticks)))
        ax.set_yticklabels(y_ticks)
    fig.tight_layout()
    _save_figure(fig, output_path)
    plt.close(fig)


def _save_combined_target_attention(
    target_attention: np.ndarray,
    token_wavelengths: np.ndarray,
    output_stem: Path,
    fold: int,
    sample_idx: int,
) -> None:
    """Save target heatmap and curve together as a compact 2-by-1 figure."""
    # The smaller height ratio assigned to the heatmap keeps it visually
    # compact while leaving the wavelength curve readable.
    fig, (heatmap_ax, curve_ax) = plt.subplots(
        2,
        1,
        figsize=(10, 7.2),
        dpi=FIGURE_DPI,
        gridspec_kw={"height_ratios": (0.78, 1.22)},
    )
    image = heatmap_ax.imshow(
        target_attention,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
    )
    heatmap_ax.set_title("Target-query attention", fontsize=TITLE_FONTSIZE)
    heatmap_ax.set_xlabel("Patch centre wavelength (nm)")
    heatmap_ax.set_ylabel("Target")
    heatmap_ax.set_xticks(np.arange(len(token_wavelengths)))
    heatmap_ax.set_xticklabels(
        [f"{value:.0f}" for value in token_wavelengths], rotation=45, ha="right"
    )
    heatmap_ax.set_yticks(np.arange(len(TARGET_NAMES)))
    heatmap_ax.set_yticklabels(
        [TARGET_DISPLAY_NAMES.get(name, name) for name in TARGET_NAMES]
    )
    fig.colorbar(image, ax=heatmap_ax, label="Attention weight", pad=0.02)

    for index, name in enumerate(TARGET_NAMES):
        curve_ax.plot(
            token_wavelengths,
            target_attention[index],
            marker="o",
            label=TARGET_DISPLAY_NAMES.get(name, name),
            color=TARGET_COLORS.get(name),
        )
    curve_ax.set_title("Target attention over wavelength", fontsize=TITLE_FONTSIZE)
    curve_ax.set_xlabel("Patch centre wavelength (nm)")
    curve_ax.set_ylabel("Attention weight")
    curve_ax.legend()
    # Gridlines are intentionally omitted from both panels.
    fig.tight_layout()
    _save_figure(fig, output_stem)
    plt.close(fig)


def visualize_sample(
    model: TA_LSTTN,
    x_sample: np.ndarray,
    y_true: np.ndarray,
    scaler_y: object,
    sample_idx: int,
    fold: int,
    spectrum_columns: list[str],
    output_dir: Path,
    device: torch.device,
) -> None:
    """Generate all attention figures for one standardized test spectrum."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features = torch.as_tensor(x_sample, dtype=torch.float32, device=device).unsqueeze(0)
    prediction, layer_attentions, target_attention = _capture_attention(model, features)
    prediction_scaled = prediction.cpu().numpy()
    prediction = np.asarray(scaler_y.inverse_transform(prediction_scaled))[0]
    target_attention = target_attention.cpu().numpy()[0]  # (targets, tokens)
    token_wavelengths = _token_wavelengths(
        spectrum_columns, model.patch_size, target_attention.shape[-1]
    )

    prefix = f"fold_{fold}_sample_{sample_idx}"
    _save_heatmap(
        target_attention,
        output_dir / f"{prefix}_target_attention",
        "TA-LSTTN target-query attention",
        "Patch centre wavelength (nm)",
        "Target",
        x_ticks=token_wavelengths,
        y_ticks=list(TARGET_NAMES),
        figsize=(9, 4.2),
    )

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=FIGURE_DPI)
    for index, name in enumerate(TARGET_NAMES):
        ax.plot(
            token_wavelengths,
            target_attention[index],
            marker="o",
            label=name,
            color=TARGET_COLORS.get(name),
        )
    ax.set_title("Target attention over wavelength", fontsize=TITLE_FONTSIZE)
    ax.set_xlabel("Patch centre wavelength (nm)")
    ax.set_ylabel("Attention weight")
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, output_dir / f"{prefix}_target_attention_curve")
    plt.close(fig)

    _save_combined_target_attention(
        target_attention,
        token_wavelengths,
        output_dir / f"{prefix}_target_attention_combined",
        fold,
        sample_idx,
    )

    for layer_index, weights in enumerate(layer_attentions, start=1):
        # weights is (batch, heads, query_tokens, key_tokens); average heads for
        # a compact layer-level map while retaining a separate per-head npy file.
        weights_np = weights.cpu().numpy()[0]
        np.save(output_dir / f"{prefix}_transformer_layer_{layer_index}_heads.npy", weights_np)
        averaged = weights_np.mean(axis=0)
        _save_heatmap(
            averaged,
            output_dir / f"{prefix}_transformer_layer_{layer_index}_attention",
            f"Transformer layer {layer_index} mean-head attention",
            "Key patch centre wavelength (nm)",
            "Query patch centre wavelength (nm)",
            x_ticks=token_wavelengths,
            y_ticks=[f"{value:.0f}" for value in token_wavelengths],
        )

    # Keep a small human-readable record linking the figure to model output.
    prediction_text = ", ".join(
        f"{name}: true={truth:.6g}, pred={pred:.6g}"
        for name, truth, pred in zip(TARGET_NAMES, y_true, prediction)
    )
    (output_dir / f"{prefix}_prediction.txt").write_text(
        prediction_text + "\n", encoding="utf-8"
    )
    print(f"Saved attention figures for fold {fold}, sample {sample_idx}: {prediction_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--fold", type=int, default=1, help="Outer test fold (1-5)")
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        default=[0],
        help="Zero-based row positions within the selected fold's test set",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fold < 1:
        raise ValueError("--fold must be at least 1")
    device = _resolve_device(args.device)
    print(f"Using device: {device}")

    folds = load_data(csv_path=args.input_csv)
    if args.fold > len(folds):
        raise ValueError(f"--fold must be between 1 and {len(folds)}")
    fold = folds[args.fold - 1]
    config = _load_config(args.model_dir)
    model_kwargs = {
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "patch_size": int(config.get("patch_size", 12)),
        "nhead": int(config.get("nhead", 4)),
        "num_layers": int(config.get("num_layers", 3)),
        "dropout": float(config.get("dropout", 0.1)),
    }
    model = TA_LSTTN(
        input_dim=int(fold["X_train"].shape[1]),
        output_dim=int(fold["y_train"].shape[1]),
        **model_kwargs,
    ).to(device)
    checkpoint = args.model_dir / f"ta_lsttn_fold_{args.fold}.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"TA-LSTTN checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)!r}")
    # Accommodate checkpoints produced by DataParallel without changing normal files.
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded {checkpoint} (input_dim={model.input_dim}, patches={model.num_patches})")

    output_dir = args.results_dir / f"fold_{args.fold}"
    for sample_idx in args.sample_indices:
        if sample_idx < 0 or sample_idx >= len(fold["X_test"]):
            raise IndexError(
                f"sample index {sample_idx} is outside test fold range "
                f"[0, {len(fold['X_test']) - 1}]"
            )
        visualize_sample(
            model,
            fold["X_test"][sample_idx],
            fold["y_test_orig"][sample_idx],
            fold["scaler_y"],
            sample_idx,
            args.fold,
            list(fold["spectrum_columns"]),
            output_dir,
            device,
        )


if __name__ == "__main__":
    main()
