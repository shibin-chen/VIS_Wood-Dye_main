"""使用吸光度光谱和 Transformer 预测红、黄、蓝染剂浓度。
输入文件默认是 ``data/absorbance_dataset.csv``，包含 253 个 ``Wave_*``光谱特征和 3 个浓度标签。

输入维度动态读取为 253 个 Wave_* 光谱特征。
输出维度动态读取为 3 个目标：- Red_mg_L
- Yellow_mg_L
- Blue_mg_L
将整条光谱切分为相邻波段 patch token：- 默认 patch_size=11
- 253 个波段对应 23 个 token
Transformer 现在可以学习不同波段区间之间的关系，不再是原来长度为 1 的伪序列。
适配新版 utils.load_data() 的 5 折分组数据结构。
外层交叉验证按完整的 5 行重复测量组划分。
每个训练折内部按组划分验证集，避免使用外层测试数据进行早停。
增加梯度裁剪、学习率衰减、patience 早停和最佳权重恢复。
每折保存 Transformer 模型及对应的 scaler_X、scaler_y。
增加预测图、Excel/CSV 预测结果、指标汇总和 basic_transformer_config.pkl。
增加 patch 大小、d_model、注意力头数、层数、训练轮数、批大小和设备等命令行参数。
保留 train_transformer(..., lr=...) 的兼容调用方式。
运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/basic_transformer.py"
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
import torch.nn.functional as functional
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
DEFAULT_PATCH_SIZE = 11
DEFAULT_D_MODEL = 128
DEFAULT_NHEAD = 8
DEFAULT_NUM_LAYERS = 4
DEFAULT_DROPOUT = 0.1
DEFAULT_EPOCHS = 200
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_VALIDATION_FRACTION = 0.2
DEFAULT_PATIENCE = 20
DEFAULT_MIN_DELTA = 1e-6
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_LR_STEP_SIZE = 50
DEFAULT_LR_GAMMA = 0.5
DEFAULT_RANDOM_STATE = 42


class BasicSpectralTransformer(nn.Module):
    """将一维光谱 patch 化后进行多输出回归的 Transformer。"""

    def __init__(
        self,
        input_length: int,
        output_dim: int,
        patch_size: int = DEFAULT_PATCH_SIZE,
        d_model: int = DEFAULT_D_MODEL,
        nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        dim_feedforward: int | None = None,
    ) -> None:
        super().__init__()
        if input_length < 1 or output_dim < 1:
            raise ValueError("input_length and output_dim must be positive")
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        if d_model < 2 or nhead < 1 or d_model % nhead != 0:
            raise ValueError("d_model must be at least 2 and divisible by nhead")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        self.input_length = input_length
        self.patch_size = patch_size
        self.num_patches = (input_length + patch_size - 1) // patch_size
        padded_length = self.num_patches * patch_size
        self.padded_length = padded_length
        self.patch_projection = nn.Linear(patch_size, d_model)
        self.position_encoding = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )
        nn.init.normal_(self.position_encoding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward or d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 3:
            if features.shape[1] != 1:
                raise ValueError("3D input must have a single channel dimension")
            features = features.squeeze(1)
        if features.ndim != 2:
            raise ValueError(
                f"Expected input shape (batch, length) or (batch, 1, length), got {tuple(features.shape)}"
            )
        if features.shape[1] > self.input_length:
            raise ValueError(
                f"Input length {features.shape[1]} exceeds configured length {self.input_length}"
            )
        if features.shape[1] < self.padded_length:
            features = functional.pad(features, (0, self.padded_length - features.shape[1]))
        patches = features.reshape(features.shape[0], self.num_patches, self.patch_size)
        tokens = self.patch_projection(patches) + self.position_encoding
        encoded = self.transformer_encoder(tokens)
        pooled = self.final_norm(encoded.mean(dim=1))
        return self.predictor(pooled)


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


def train_transformer(
    model: BasicSpectralTransformer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LEARNING_RATE,
    device: torch.device | str = "cpu",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    lr_step_size: int = DEFAULT_LR_STEP_SIZE,
    lr_gamma: float = DEFAULT_LR_GAMMA,
    return_history: bool = False,
) -> BasicSpectralTransformer | tuple[BasicSpectralTransformer, dict[str, list[float] | int]]:
    """训练 Transformer，并在验证损失不再改善时恢复最佳权重。"""
    if epochs < 1 or patience < 1 or lr_step_size < 1:
        raise ValueError("epochs, patience and lr_step_size must be positive")
    if lr <= 0 or not np.isfinite(lr):
        raise ValueError("lr must be finite and positive")
    if weight_decay < 0 or not np.isfinite(weight_decay):
        raise ValueError("weight_decay must be finite and non-negative")
    if min_delta < 0 or not np.isfinite(min_delta):
        raise ValueError("min_delta must be finite and non-negative")
    if grad_clip <= 0 or not np.isfinite(grad_clip):
        raise ValueError("grad_clip must be finite and positive")
    if not 0 < lr_gamma <= 1 or not np.isfinite(lr_gamma):
        raise ValueError("lr_gamma must be finite and in the range (0, 1]")
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError("train_loader and validation_loader must not be empty")

    target_device = torch.device(device)
    model = model.to(target_device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=lr_step_size,
        gamma=lr_gamma,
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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

        scheduler.step()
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


def run_basic_transformer_experiment(
    patch_size: int = DEFAULT_PATCH_SIZE,
    d_model: int = DEFAULT_D_MODEL,
    nhead: int = DEFAULT_NHEAD,
    num_layers: int = DEFAULT_NUM_LAYERS,
    dropout: float = DEFAULT_DROPOUT,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    lr_step_size: int = DEFAULT_LR_STEP_SIZE,
    lr_gamma: float = DEFAULT_LR_GAMMA,
    random_state: int = DEFAULT_RANDOM_STATE,
    device: str = "auto",
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """训练每一折 Transformer，并汇总全部外层测试折预测。"""
    if patch_size < 1 or d_model < 2 or nhead < 1 or d_model % nhead != 0:
        raise ValueError("patch_size must be positive and d_model (at least 2) divisible by nhead")
    if num_layers < 1 or batch_size < 1:
        raise ValueError("num_layers and batch_size must be positive")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in the range [0, 1)")

    target_device = _resolve_device(device)
    csv_path = Path(csv_path).expanduser().resolve()
    model_dir = Path(model_dir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    folds = load_data(csv_path=csv_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"开始 Basic Transformer 吸光度实验，设备: {target_device}")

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

        model = BasicSpectralTransformer(
            input_length=fold["X_train"].shape[1],
            output_dim=fold["y_train"].shape[1],
            patch_size=patch_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        print(
            f"训练第 {fold_number}/{len(folds)} 折 Transformer 模型 "
            f"（train={len(train_rows)}，validation={len(validation_rows)} 行）..."
        )
        model, history = train_transformer(
            model,
            train_loader,
            validation_loader,
            epochs=epochs,
            lr=learning_rate,
            device=target_device,
            weight_decay=weight_decay,
            patience=patience,
            min_delta=min_delta,
            grad_clip=grad_clip,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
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

        torch.save(model.state_dict(), model_dir / f"basic_transformer_fold_{fold_number}.pth")
        joblib.dump(
            fold["scaler_X"],
            model_dir / f"basic_transformer_fold_{fold_number}_scaler_X.pkl",
        )
        joblib.dump(
            fold["scaler_y"],
            model_dir / f"basic_transformer_fold_{fold_number}_scaler_y.pkl",
        )

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_group_ids)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="Basic Transformer Absorbance (5-fold CV)",
        cv_predictions=cv_predictions,
    )
    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="Basic Transformer Absorbance (5-fold CV)",
        save_path=results_dir / "basic_transformer_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "basic_transformer_predictions.xlsx",
        )
    except ImportError as exc:
        fallback = results_dir / "basic_transformer_predictions.csv"
        import pandas as pd

        pd.DataFrame(
            _prediction_csv_data(y_true, y_pred, prediction_groups)
        ).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    save_results_to_csv(
        metrics,
        "Basic_Transformer_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "patch_size": patch_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "validation_fraction": validation_fraction,
            "patience": patience,
            "min_delta": min_delta,
            "grad_clip": grad_clip,
            "lr_step_size": lr_step_size,
            "lr_gamma": lr_gamma,
            "random_state": random_state,
            "device": str(target_device),
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
            "histories": histories,
        },
        model_dir / "basic_transformer_config.pkl",
    )

    print("Basic Transformer 吸光度实验完成")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、Transformer 参数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--nhead", type=int, default=DEFAULT_NHEAD)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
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
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--lr-step-size", type=int, default=DEFAULT_LR_STEP_SIZE)
    parser.add_argument("--lr-gamma", type=float, default=DEFAULT_LR_GAMMA)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_basic_transformer_experiment(
        patch_size=args.patch_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        validation_fraction=args.validation_fraction,
        patience=args.patience,
        min_delta=args.min_delta,
        grad_clip=args.grad_clip,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        random_state=args.random_state,
        device=args.device,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
