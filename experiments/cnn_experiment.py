"""使用吸光度光谱和 PyTorch 1D-CNN 预测红、黄、蓝染剂浓度。
输入文件默认是 ``data/absorbance_dataset.csv``，包含 253 个 ``Wave_*``光谱特征和 3 个浓度标签。每个浓度组合有连续 5 行重复测量，外层交叉验证，由 ``utils.load_data`` 按完整测量组完成。每个外层训练折再按组划分验证集，早停不会使用外层测试数据。

CNN 输入支持 (batch, 253) 和 (batch, 1, 253) 两种形式。
增加预测图、Excel/CSV 预测结果、指标汇总和 cnn_config.pkl。
增加卷积通道、全连接层、训练轮数、批大小、设备等命令行参数。
保留 train_cnn_model(..., lr=...) 的兼容调用方式。

CNN 实际输入输出形状检查通过：(batch, 253) -> (batch, 3)。
两折小样本训练、早停、模型保存和结果导出测试通过。

运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/cnn_experiment.py"
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

try:
    # 直接从 experiments 目录运行脚本时使用此导入方式。
    from utils import (
        DEFAULT_CSV_PATH,
        DEFAULT_RESULTS_DIR,
        TARGET_NAMES,
        evaluate_model,
        load_data,
        plot_predictions,
        save_predictions_to_excel,
        save_results_to_csv,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - 仅在包方式导入时触发
    if exc.name != "utils":
        raise
    from .utils import (
        DEFAULT_CSV_PATH,
        DEFAULT_RESULTS_DIR,
        TARGET_NAMES,
        evaluate_model,
        load_data,
        plot_predictions,
        save_predictions_to_excel,
        save_results_to_csv,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "experiments" / "models"
DEFAULT_CHANNELS = (32, 64, 128)
DEFAULT_HIDDEN_DIMS = (256, 128)
DEFAULT_DROPOUT = 0.3
DEFAULT_EPOCHS = 200
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_VALIDATION_FRACTION = 0.2
DEFAULT_PATIENCE = 20
DEFAULT_MIN_DELTA = 1e-6
DEFAULT_RANDOM_STATE = 42


class CNNRegressor(nn.Module):
    """面向一维光谱信号的多输出卷积回归网络。"""

    def __init__(
        self,
        input_length: int,
        output_dim: int,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        if input_length < 1 or output_dim < 1:
            raise ValueError("input_length and output_dim must be positive")
        if len(channels) != 3 or any(width < 1 for width in channels):
            raise ValueError("channels must contain three positive widths")
        if not hidden_dims or any(width < 1 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive widths")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        first, second, third = channels
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, first, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(first, second, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(second, third, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),
        )

        fully_connected: list[nn.Module] = []
        previous_dim = third * 32
        for width in hidden_dims:
            fully_connected.extend(
                [nn.Linear(previous_dim, width), nn.ReLU(), nn.Dropout(dropout)]
            )
            previous_dim = width
        fully_connected.append(nn.Linear(previous_dim, output_dim))
        self.fc_layers = nn.Sequential(*fully_connected)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        elif features.ndim != 3:
            raise ValueError(
                f"Expected input shape (batch, length) or (batch, 1, length), got {tuple(features.shape)}"
            )
        features = self.conv_layers(features)
        features = torch.flatten(features, start_dim=1)
        return self.fc_layers(features)


def _set_random_seed(seed: int) -> None:
    """固定 NumPy/PyTorch 随机性，便于复现实验。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> torch.device:
    """解析 ``auto``、``cpu`` 或 ``cuda`` 设备设置。"""
    normalized = device.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu' or 'cuda'")
    return torch.device(normalized)


def _split_validation_rows(
    group_ids: np.ndarray,
    validation_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按完整测量组划分训练行和验证行。"""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(np.unique(group_ids)) < 2:
        raise ValueError("At least two measurement groups are required for validation")
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state,
    )
    return next(splitter.split(np.zeros(len(group_ids)), groups=group_ids))


def train_cnn_model(
    model: CNNRegressor,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LEARNING_RATE,
    device: torch.device | str = "cpu",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    return_history: bool = False,
) -> CNNRegressor | tuple[CNNRegressor, dict[str, list[float] | int]]:
    """训练 CNN，并在验证损失不再改善时恢复最佳权重。"""
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if lr <= 0 or not np.isfinite(lr):
        raise ValueError("lr must be finite and positive")
    if weight_decay < 0 or not np.isfinite(weight_decay):
        raise ValueError("weight_decay must be finite and non-negative")
    if min_delta < 0 or not np.isfinite(min_delta):
        raise ValueError("min_delta must be finite and non-negative")
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError("train_loader and validation_loader must not be empty")

    target_device = torch.device(device)
    model = model.to(target_device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: dict[str, list[float] | int] = {
        "train_loss": [],
        "validation_loss": [],
        "best_epoch": 0,
    }

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        for features, targets in train_loader:
            features = features.to(target_device)
            targets = targets.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item()
        train_loss = train_loss_total / len(train_loader)

        model.eval()
        validation_loss_total = 0.0
        with torch.no_grad():
            for features, targets in validation_loader:
                features = features.to(target_device)
                targets = targets.to(target_device)
                validation_loss_total += criterion(
                    model(features), targets
                ).item()
        validation_loss = validation_loss_total / len(validation_loader)
        history["train_loss"].append(train_loss)  # type: ignore[union-attr]
        history["validation_loss"].append(validation_loss)  # type: ignore[union-attr]

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 20 == 0:
            print(
                f"  Epoch {epoch:03d}: train_loss={train_loss:.6f}, "
                f"val_loss={validation_loss:.6f}"
            )
        if epochs_without_improvement >= patience:
            print(f"  早停：第 {epoch} 轮，最佳验证轮次为 {history['best_epoch']}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if return_history:
        return model, history
    return model


def _prediction_csv_data(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """构造 Excel 不可用时的 CSV 回退数据。"""
    data: dict[str, np.ndarray] = {"ConcentrationGroup": group_ids}
    for index, name in enumerate(TARGET_NAMES):
        data[f"{name}_True"] = y_true[:, index]
        data[f"{name}_Pred"] = y_pred[:, index]
    return data


def run_cnn_experiment(
    channels: Sequence[int] = DEFAULT_CHANNELS,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    dropout: float = DEFAULT_DROPOUT,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    random_state: int = DEFAULT_RANDOM_STATE,
    device: str = "auto",
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """训练每一折 CNN，并汇总全部外层测试折的 out-of-fold 预测。"""
    if len(channels) != 3 or any(width < 1 for width in channels):
        raise ValueError("channels must contain three positive widths")
    if not hidden_dims or any(width < 1 for width in hidden_dims):
        raise ValueError("hidden_dims must contain positive widths")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in the range [0, 1)")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    target_device = _resolve_device(device)
    csv_path = Path(csv_path).expanduser().resolve()
    model_dir = Path(model_dir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    folds = load_data(csv_path=csv_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"开始 CNN 吸光度实验，设备: {target_device}")

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_group_ids: list[np.ndarray] = []
    cv_predictions: list[tuple[np.ndarray, np.ndarray]] = []
    histories: dict[int, dict[str, list[float] | int]] = {}

    for fold in folds:
        fold_number = fold["fold"]
        _set_random_seed(random_state + fold_number)
        train_rows, validation_rows = _split_validation_rows(
            fold["train_group_ids"],
            validation_fraction,
            random_state + fold_number,
        )
        train_dataset = TensorDataset(
            torch.as_tensor(fold["X_train"][train_rows], dtype=torch.float32),
            torch.as_tensor(fold["y_train"][train_rows], dtype=torch.float32),
        )
        validation_dataset = TensorDataset(
            torch.as_tensor(fold["X_train"][validation_rows], dtype=torch.float32),
            torch.as_tensor(fold["y_train"][validation_rows], dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
        )

        model = CNNRegressor(
            input_length=fold["X_train"].shape[1],
            output_dim=fold["y_train"].shape[1],
            channels=channels,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
        print(
            f"训练第 {fold_number}/{len(folds)} 折 CNN 模型 "
            f"（train={len(train_rows)}，validation={len(validation_rows)} 行）..."
        )
        model, history = train_cnn_model(
            model,
            train_loader,
            validation_loader,
            epochs=epochs,
            lr=learning_rate,
            device=target_device,
            weight_decay=weight_decay,
            patience=patience,
            min_delta=min_delta,
            return_history=True,
        )
        histories[fold_number] = history

        test_tensor = torch.as_tensor(fold["X_test"], dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(test_tensor.to(target_device)).cpu().numpy()
        y_pred_orig = fold["scaler_y"].inverse_transform(y_pred_scaled)
        y_test_orig = fold["y_test_orig"]
        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        all_group_ids.append(fold["test_group_ids"])
        cv_predictions.append((y_test_orig, y_pred_orig))

        torch.save(model.state_dict(), model_dir / f"cnn_fold_{fold_number}.pth")
        joblib.dump(
            fold["scaler_X"], model_dir / f"cnn_fold_{fold_number}_scaler_X.pkl"
        )
        joblib.dump(
            fold["scaler_y"], model_dir / f"cnn_fold_{fold_number}_scaler_y.pkl"
        )

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_group_ids)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="CNN Absorbance (5-fold CV)",
        cv_predictions=cv_predictions,
    )
    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="CNN Absorbance (5-fold CV)",
        save_path=results_dir / "cnn_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "cnn_predictions.xlsx",
        )
    except ImportError as exc:
        fallback = results_dir / "cnn_predictions.csv"
        import pandas as pd

        pd.DataFrame(
            _prediction_csv_data(y_true, y_pred, prediction_groups)
        ).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    save_results_to_csv(
        metrics,
        "CNN_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "channels": tuple(channels),
            "hidden_dims": tuple(hidden_dims),
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "validation_fraction": validation_fraction,
            "patience": patience,
            "min_delta": min_delta,
            "random_state": random_state,
            "device": str(target_device),
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
            "histories": histories,
        },
        model_dir / "cnn_config.pkl",
    )

    print("CNN 吸光度实验完成")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、CNN 参数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument(
        "--channels", type=int, nargs=3, default=list(DEFAULT_CHANNELS)
    )
    parser.add_argument(
        "--hidden-dims", type=int, nargs="+", default=list(DEFAULT_HIDDEN_DIMS)
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cnn_experiment(
        channels=args.channels,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        validation_fraction=args.validation_fraction,
        patience=args.patience,
        min_delta=args.min_delta,
        random_state=args.random_state,
        device=args.device,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
