"""Gradient interpretation for a trained TA-LSTTN absorbance model.

主要适配内容：
- 使用 253 个 Wave_* 吸光度特征。
- 使用 Red_mg_L、Yellow_mg_L、Blue_mg_L 三个目标。
- 直接加载 TA_LSTTN.py 训练生成的逐折模型权重。
- 保持按 5 次重复测量分组的外层测试集划分。
- 使用评估模式，避免 Dropout 导致梯度解释不稳定。
- 支持普通输入梯度和 Integrated Gradients。
- 梯度换算为 mg/L per original absorbance unit。
- 结果独立保存到：
experiments/results/ta_lsttn_gradient_interpreter/fold_<fold>/
运行示例：
python experiments/TA_LSTTN_with_gradientInterpreter.py \
  --fold 1 \
  --sample-indices 0 3 8 \
  --ig-steps 64 \
  --device auto

The VIS absorbance CSV has 253 ``Wave_*`` columns (400.0--700.5 nm), followed
by the three concentration targets ``Red_mg_L``, ``Yellow_mg_L`` and
``Blue_mg_L``.  Five consecutive rows belong to one concentration group.  This
script uses :func:`utils.load_data`, so its selected examples always come from
the requested *outer test fold* and use exactly that fold's training-fitted
standardizers.  It never trains or changes ``TA_LSTTN.py``.

The script writes three kinds of explanation for each requested test sample:

* ordinary input gradients in physical units, ``|d prediction (mg/L) /
  d absorbance|``;
* Integrated Gradients relative to the standardized zero baseline (the mean
  training spectrum of the selected fold), in mg/L contribution units;
* figures, CSV data and a prediction record under an independent result path.

Examples
--------
From the project root::

    python experiments/TA_LSTTN_with_gradientInterpreter.py --fold 1
    python experiments/TA_LSTTN_with_gradientInterpreter.py \
        --fold 2 --sample-indices 0 3 8 --ig-steps 64 --device cuda

The default checkpoint is ``experiments/models/ta_lsttn_fold_<fold>.pth`` and
the default output directory is ``experiments/results/ta_lsttn_gradient_interpreter``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

try:  # Direct execution: experiments/ is automatically on sys.path.
    from TA_LSTTN import (
        DEFAULT_HIDDEN_DIM,
        DEFAULT_NHEAD,
        DEFAULT_NUM_LAYERS,
        TA_LSTTN,
    )
    from lsttn_regression import DEFAULT_DROPOUT, DEFAULT_PATCH_SIZE, _resolve_device
    from utils import DEFAULT_CSV_PATH, TARGET_NAMES, load_data
except ModuleNotFoundError:  # Package execution: python -m experiments....
    from .TA_LSTTN import (
        DEFAULT_HIDDEN_DIM,
        DEFAULT_NHEAD,
        DEFAULT_NUM_LAYERS,
        TA_LSTTN,
    )
    from .lsttn_regression import DEFAULT_DROPOUT, DEFAULT_PATCH_SIZE, _resolve_device
    from .utils import DEFAULT_CSV_PATH, TARGET_NAMES, load_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "experiments" / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "ta_lsttn_gradient_interpreter"
DEFAULT_CONFIG_NAME = "ta_lsttn_config.pkl"


def _numeric_wavelengths(spectrum_columns: Iterable[str]) -> np.ndarray:
    """Extract numeric wavelengths from column names such as ``Wave_400.0nm``."""
    wavelengths: list[float] = []
    for index, column in enumerate(spectrum_columns):
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(column))
        wavelengths.append(float(match.group(1)) if match else float(index))
    return np.asarray(wavelengths, dtype=np.float64)


def _load_config(model_dir: Path) -> dict[str, object]:
    """Read optional TA-LSTTN constructor settings saved during training."""
    config_path = model_dir / DEFAULT_CONFIG_NAME
    if not config_path.is_file():
        print(f"Warning: config not found at {config_path}; using TA-LSTTN defaults.")
        return {}
    config = joblib.load(config_path)
    if not isinstance(config, dict):
        raise TypeError(f"Expected a dict in {config_path}, got {type(config)!r}")
    return config


def _load_checkpoint(model: TA_LSTTN, checkpoint: Path, device: torch.device) -> None:
    """Load a normal or DataParallel state dict without silently relaxing keys."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"TA-LSTTN checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)!r}")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def load_ta_lsttn_for_fold(
    fold: dict[str, object],
    model_dir: Path,
    device: torch.device,
) -> TA_LSTTN:
    """Construct the saved TA-LSTTN that corresponds to one outer data fold."""
    config = _load_config(model_dir)
    current_columns = list(fold["spectrum_columns"])
    saved_columns = config.get("spectrum_columns")
    if saved_columns is not None and list(saved_columns) != current_columns:
        raise ValueError(
            "The CSV Wave_* column order differs from the data used to train this checkpoint."
        )

    model = TA_LSTTN(
        input_dim=int(np.asarray(fold["X_train"]).shape[1]),
        output_dim=int(np.asarray(fold["y_train"]).shape[1]),
        hidden_dim=int(config.get("hidden_dim", DEFAULT_HIDDEN_DIM)),
        patch_size=int(config.get("patch_size", DEFAULT_PATCH_SIZE)),
        nhead=int(config.get("nhead", DEFAULT_NHEAD)),
        num_layers=int(config.get("num_layers", DEFAULT_NUM_LAYERS)),
        dropout=float(config.get("dropout", DEFAULT_DROPOUT)),
    ).to(device)
    checkpoint = model_dir / f"ta_lsttn_fold_{fold['fold']}.pth"
    _load_checkpoint(model, checkpoint, device)
    model.eval()
    print(
        f"Loaded {checkpoint.name}: input_dim={model.input_dim}, "
        f"patches={model.num_patches}, outputs={model.output_dim}"
    )
    return model


class GradientInterpreter:
    """Deterministic gradient and Integrated-Gradients interpreter for TA-LSTTN.

    The model stays in evaluation mode.  This is important because TA-LSTTN
    contains dropout: switching to training mode makes explanations vary from
    run to run and is not required for autograd.
    """

    def __init__(
        self,
        model: TA_LSTTN,
        device: torch.device,
        input_scale: np.ndarray,
        target_scale: np.ndarray,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.input_scale = torch.as_tensor(input_scale, dtype=torch.float32, device=device)
        self.target_scale = torch.as_tensor(target_scale, dtype=torch.float32, device=device)
        self.model.eval()

    def _as_batch(self, features: np.ndarray | torch.Tensor) -> torch.Tensor:
        values = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if values.ndim != 2:
            raise ValueError(f"Expected shape (features,) or (batch, features), got {tuple(values.shape)}")
        if values.shape[1] != self.model.input_dim:
            raise ValueError(
                f"Expected {self.model.input_dim} Wave_* values, got {values.shape[1]}"
            )
        return values

    def input_gradients(
        self,
        features: np.ndarray | torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return raw-unit gradients and predictions for all output targets.

        Input features and model outputs are standardized.  The returned
        gradients are converted with ``target_scale / input_scale`` to obtain
        ``mg/L per original absorbance unit``.  Values retain their sign.
        """
        values = self._as_batch(features).clone().detach().requires_grad_(True)
        prediction_scaled = self.model(values)
        gradients: list[torch.Tensor] = []
        for target_index in range(prediction_scaled.shape[1]):
            gradient = torch.autograd.grad(
                prediction_scaled[:, target_index].sum(),
                values,
                retain_graph=target_index < prediction_scaled.shape[1] - 1,
                create_graph=False,
            )[0]
            gradients.append(gradient)
        gradient_scaled = torch.stack(gradients, dim=1)
        conversion = self.target_scale.view(1, -1, 1) / self.input_scale.view(1, 1, -1)
        gradient_raw = gradient_scaled * conversion
        return (
            gradient_raw.detach().cpu().numpy(),
            prediction_scaled.detach().cpu().numpy(),
        )

    def integrated_gradients(
        self,
        features: np.ndarray | torch.Tensor,
        target_index: int,
        steps: int = 64,
    ) -> np.ndarray:
        """Calculate IG from the normalized-zero (training-mean) spectrum.

        The returned value is a signed contribution in mg/L.  Trapezoidal
        integration is used; increasing ``steps`` improves the approximation.
        """
        if steps < 2:
            raise ValueError("steps must be at least 2")
        values = self._as_batch(features)
        if values.shape[0] != 1:
            raise ValueError("Integrated Gradients currently accepts one spectrum at a time")
        if not 0 <= target_index < self.model.output_dim:
            raise IndexError(f"target_index must be in [0, {self.model.output_dim - 1}]")

        baseline = torch.zeros_like(values)
        alphas = torch.linspace(0.0, 1.0, steps + 1, device=self.device)
        path_gradients: list[torch.Tensor] = []
        for alpha in alphas:
            point = (baseline + alpha * (values - baseline)).detach().requires_grad_(True)
            output = self.model(point)[:, target_index].sum()
            path_gradients.append(torch.autograd.grad(output, point)[0])
        stacked = torch.stack(path_gradients, dim=0)
        average_gradient = 0.5 * (stacked[:-1] + stacked[1:]).mean(dim=0)
        # x is standardized; multiplying by target scale expresses attribution in mg/L.
        attribution = (values - baseline) * average_gradient * self.target_scale[target_index]
        return attribution.detach().cpu().numpy()


def _sample_prefix(fold_number: int, sample_index: int) -> str:
    return f"fold_{fold_number}_sample_{sample_index}"


def _save_sample_figure(
    raw_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    gradients: np.ndarray,
    integrated_gradients: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    output_path: Path,
    fold_number: int,
    sample_index: int,
) -> None:
    """Save a three-panel, target-specific spectrum/importance report."""
    figure, axes = plt.subplots(len(target_names), 2, figsize=(15, 3.8 * len(target_names)))
    axes = np.atleast_2d(axes)
    for target_index, target_name in enumerate(target_names):
        spectrum_axis, importance_axis = axes[target_index]
        spectrum_axis.plot(wavelengths, raw_spectrum, color="tab:blue", linewidth=1.2)
        spectrum_axis.set_title(
            f"{target_name}: true={y_true[target_index]:.4g}, "
            f"pred={y_pred[target_index]:.4g} mg/L"
        )
        spectrum_axis.set_xlabel("Wavelength (nm)")
        spectrum_axis.set_ylabel("Absorbance")
        spectrum_axis.grid(alpha=0.25)

        importance_axis.plot(
            wavelengths,
            np.abs(gradients[target_index]),
            color="tab:red",
            linewidth=1.1,
            label=r"$|d\hat{y}/d x|$",
        )
        importance_axis.plot(
            wavelengths,
            np.abs(integrated_gradients[target_index]),
            color="tab:green",
            linewidth=1.0,
            alpha=0.85,
            label="|Integrated Gradient|",
        )
        importance_axis.set_title(f"{target_name} input importance")
        importance_axis.set_xlabel("Wavelength (nm)")
        importance_axis.set_ylabel("Gradient / contribution")
        importance_axis.legend()
        importance_axis.grid(alpha=0.25)
    figure.suptitle(
        f"TA-LSTTN gradient interpretation — fold {fold_number}, test sample {sample_index}",
        y=1.01,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)


def _save_component_comparison(
    wavelengths: np.ndarray,
    gradients: np.ndarray,
    target_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    for index, name in enumerate(target_names):
        axis.plot(wavelengths, np.abs(gradients[index]), linewidth=1.15, label=name)
    axis.set_title(title)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel(r"$|d\hat{y}\;(mg/L) / d x\;(absorbance)|$")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)


def _save_sample_data(
    output_dir: Path,
    prefix: str,
    wavelengths: np.ndarray,
    gradients: np.ndarray,
    integrated_gradients: np.ndarray,
    target_names: list[str],
) -> None:
    data: dict[str, np.ndarray] = {"Wavelength_nm": wavelengths}
    for target_index, target_name in enumerate(target_names):
        data[f"{target_name}_gradient_mg_L_per_absorbance"] = gradients[target_index]
        data[f"{target_name}_abs_gradient_mg_L_per_absorbance"] = np.abs(gradients[target_index])
        data[f"{target_name}_integrated_gradient_mg_L"] = integrated_gradients[target_index]
        data[f"{target_name}_abs_integrated_gradient_mg_L"] = np.abs(
            integrated_gradients[target_index]
        )
    pd.DataFrame(data).to_csv(output_dir / f"{prefix}_importance.csv", index=False)


def interpret_sample(
    interpreter: GradientInterpreter,
    fold: dict[str, object],
    sample_index: int,
    output_dir: Path,
    ig_steps: int,
) -> None:
    """Explain one standardized outer-test spectrum and save its artifacts."""
    x_test = np.asarray(fold["X_test"])
    if sample_index < 0 or sample_index >= len(x_test):
        raise IndexError(f"sample index {sample_index} is outside [0, {len(x_test) - 1}]")

    features = x_test[sample_index]
    gradients_batch, prediction_scaled = interpreter.input_gradients(features)
    gradients = gradients_batch[0]
    integrated = np.vstack(
        [
            interpreter.integrated_gradients(features, target_index, steps=ig_steps)[0]
            for target_index in range(len(TARGET_NAMES))
        ]
    )
    scaler_x = fold["scaler_X"]
    scaler_y = fold["scaler_y"]
    raw_spectrum = np.asarray(scaler_x.inverse_transform(features.reshape(1, -1)))[0]
    prediction = np.asarray(scaler_y.inverse_transform(prediction_scaled))[0]
    y_true = np.asarray(fold["y_test_orig"])[sample_index]
    wavelengths = _numeric_wavelengths(fold["spectrum_columns"])
    target_names = list(fold["target_names"])
    fold_number = int(fold["fold"])
    prefix = _sample_prefix(fold_number, sample_index)

    _save_sample_figure(
        raw_spectrum,
        wavelengths,
        gradients,
        integrated,
        y_true,
        prediction,
        target_names,
        output_dir / f"{prefix}_gradient_report.png",
        fold_number,
        sample_index,
    )
    _save_component_comparison(
        wavelengths,
        gradients,
        target_names,
        output_dir / f"{prefix}_gradient_comparison.png",
        f"TA-LSTTN absolute input gradients — fold {fold_number}, sample {sample_index}",
    )
    _save_sample_data(output_dir, prefix, wavelengths, gradients, integrated, target_names)
    prediction_text = ", ".join(
        f"{name}: true={true_value:.6g}, pred={predicted_value:.6g} mg/L"
        for name, true_value, predicted_value in zip(target_names, y_true, prediction)
    )
    (output_dir / f"{prefix}_prediction.txt").write_text(prediction_text + "\n", encoding="utf-8")
    print(f"Saved explanation for {prefix}: {prediction_text}")


def save_global_gradient_summary(
    interpreter: GradientInterpreter,
    fold: dict[str, object],
    output_dir: Path,
    sample_count: int,
) -> None:
    """Average absolute gradients over the first requested outer-test samples."""
    if sample_count < 1:
        return
    x_test = np.asarray(fold["X_test"])
    used_count = min(sample_count, len(x_test))
    gradient_sum = np.zeros((len(TARGET_NAMES), x_test.shape[1]), dtype=np.float64)
    for index in range(used_count):
        gradients, _ = interpreter.input_gradients(x_test[index])
        gradient_sum += np.abs(gradients[0])
    average = gradient_sum / used_count
    wavelengths = _numeric_wavelengths(fold["spectrum_columns"])
    target_names = list(fold["target_names"])
    fold_number = int(fold["fold"])
    _save_component_comparison(
        wavelengths,
        average,
        target_names,
        output_dir / f"fold_{fold_number}_global_mean_absolute_gradient.png",
        f"TA-LSTTN mean absolute input gradients — fold {fold_number}, n={used_count}",
    )
    data: dict[str, np.ndarray] = {"Wavelength_nm": wavelengths}
    for target_index, target_name in enumerate(target_names):
        data[f"{target_name}_mean_abs_gradient_mg_L_per_absorbance"] = average[target_index]
    pd.DataFrame(data).to_csv(
        output_dir / f"fold_{fold_number}_global_mean_absolute_gradient.csv",
        index=False,
    )
    print(f"Saved global mean absolute gradient summary using {used_count} outer-test spectra.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--fold", type=int, default=1, help="Outer test fold (1-5).")
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        default=[0],
        help="Zero-based row positions within the selected fold's outer test set.",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=64,
        help="Integrated-Gradients trapezoid intervals; must be at least 2.",
    )
    parser.add_argument(
        "--global-samples",
        type=int,
        default=50,
        help="Number of selected-fold outer-test rows for mean absolute gradients; 0 disables it.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fold < 1:
        raise ValueError("--fold must be at least 1")
    if args.ig_steps < 2:
        raise ValueError("--ig-steps must be at least 2")
    if args.global_samples < 0:
        raise ValueError("--global-samples must be non-negative")

    device = _resolve_device(args.device)
    print(f"Using device: {device}")
    folds = load_data(csv_path=args.input_csv)
    if args.fold > len(folds):
        raise ValueError(f"--fold must be between 1 and {len(folds)}")
    fold = folds[args.fold - 1]
    model_dir = args.model_dir.expanduser().resolve()
    output_dir = args.results_dir.expanduser().resolve() / f"fold_{args.fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_ta_lsttn_for_fold(fold, model_dir, device)
    scaler_x = fold["scaler_X"]
    scaler_y = fold["scaler_y"]
    interpreter = GradientInterpreter(
        model,
        device,
        input_scale=np.asarray(scaler_x.scale_, dtype=np.float32),
        target_scale=np.asarray(scaler_y.scale_, dtype=np.float32),
    )
    metadata = {
        "input_csv": str(args.input_csv.expanduser().resolve()),
        "model_dir": str(model_dir),
        "fold": int(args.fold),
        "sample_indices": args.sample_indices,
        "ig_steps": int(args.ig_steps),
        "global_samples": int(args.global_samples),
        "device": str(device),
        "spectrum_columns": list(fold["spectrum_columns"]),
        "target_names": list(fold["target_names"]),
        "gradient_units": "mg/L per original absorbance unit",
        "integrated_gradients_baseline": "standardized zero = selected-fold training mean spectrum",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for sample_index in dict.fromkeys(args.sample_indices):
        interpret_sample(interpreter, fold, sample_index, output_dir, args.ig_steps)
    save_global_gradient_summary(interpreter, fold, output_dir, args.global_samples)
    print(f"All TA-LSTTN gradient interpretation artifacts are in: {output_dir}")


if __name__ == "__main__":
    main()
