"""Target-Aware Long-Short Term Trend Network (TA-LSTTN) VIS 木材染剂浓度回归模型。

运行方式：
python "VIS_Wood Dye_main/experiments/TA_LSTTN.py" \
  --hidden-dim 64 \
  --nhead 4 \
  --num-layers 3 \
  --batch-size 32 \
  --device cuda

python "/home/shibin/VIS_Wood Dye_main/experiments/TA_LSTTN.py"
"""

from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    from lsttn_regression import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_DROPOUT,
        DEFAULT_EPOCHS,
        DEFAULT_GRAD_CLIP,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_MIN_DELTA,
        DEFAULT_MODEL_DIR,
        DEFAULT_NHEAD,
        DEFAULT_NUM_LAYERS,
        DEFAULT_PATCH_SIZE,
        DEFAULT_RANDOM_STATE,
        DEFAULT_VALIDATION_FRACTION,
        SpectralLSTTN,
        _prediction_csv_data,
        _resolve_device,
        _set_random_seed,
        _split_validation_rows,
    )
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
except ModuleNotFoundError as exc:  # pragma: no cover - 包方式导入时触发
    if exc.name not in {"lsttn_regression", "utils"}:
        raise
    from .lsttn_regression import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_DROPOUT,
        DEFAULT_EPOCHS,
        DEFAULT_GRAD_CLIP,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_MIN_DELTA,
        DEFAULT_MODEL_DIR,
        DEFAULT_NHEAD,
        DEFAULT_NUM_LAYERS,
        DEFAULT_PATCH_SIZE,
        DEFAULT_RANDOM_STATE,
        DEFAULT_VALIDATION_FRACTION,
        SpectralLSTTN,
        _prediction_csv_data,
        _resolve_device,
        _set_random_seed,
        _split_validation_rows,
    )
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


DEFAULT_LEARNING_RATE = 8e-4
DEFAULT_WEIGHT_DECAY = 1e-5
# TA-LSTTN structure/training configuration changed from V2 as requested.
DEFAULT_HIDDEN_DIM = 64
DEFAULT_NHEAD = 4
DEFAULT_NUM_LAYERS = 3
DEFAULT_BATCH_SIZE = 32
DEFAULT_PATIENCE = 25
DEFAULT_LR_PATIENCE = 8
DEFAULT_LR_FACTOR = 0.5
DEFAULT_MIN_LR = 1e-6
DEFAULT_TAIL_WEIGHT = 0.0
DEFAULT_TAIL_THRESHOLD = 0.9
DEFAULT_MAX_SAMPLE_WEIGHT = 2.0
DEFAULT_YELLOW_LOSS_WEIGHT = 1.0
DEFAULT_RESIDUAL_GATE = 0.15


class TA_LSTTN(SpectralLSTTN):
    """共享基线加目标专属残差的紧凑 LSTTN。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        patch_size: int = DEFAULT_PATCH_SIZE,
        nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        # 共享基线直接保留原 LSTTN predictor，目标分支只提供小残差。
        self.shared_projection = nn.Sequential(
            nn.Linear(32 + 64, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.target_queries = nn.Parameter(torch.empty(output_dim, hidden_dim))
        nn.init.normal_(self.target_queries, std=0.02)
        self.target_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
        )
        self.task_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(64 + 32),
                    nn.Linear(64 + 32, 24),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(24, 1),
                )
                for _ in range(output_dim)
            ]
        )
        # 黄色在 V1 的中浓度区间更不稳定，给它更保守的残差初值；训练仍可自动调节。
        initial_gates = [DEFAULT_RESIDUAL_GATE] * output_dim
        if output_dim >= 2:
            initial_gates[1] = DEFAULT_RESIDUAL_GATE * 0.4
        initial_logits = [math.log(value / (1.0 - value)) for value in initial_gates]
        self.residual_gates = nn.Parameter(torch.tensor(initial_logits))
        self.target_attention_weights: torch.Tensor | None = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        if features.ndim != 3 or features.shape[1] != 1:
            raise ValueError("Expected input shape (batch, length) or (batch, 1, length)")
        if features.shape[2] > self.input_dim:
            raise ValueError(
                f"Input length {features.shape[2]} exceeds configured length {self.input_dim}"
            )
        if features.shape[2] < self.input_dim:
            features = functional.pad(features, (0, self.input_dim - features.shape[2]))
        if features.shape[2] < self.padded_length:
            features = functional.pad(features, (0, self.padded_length - self.input_dim))

        tokens = self.input_embedding(features).transpose(1, 2)
        tokens = self.transformer_encoder(tokens + self.pos_encoding)
        sequence = tokens.transpose(1, 2)
        trend_features = torch.cat(
            [self.long_trend_extractor(sequence), self.short_trend_extractor(sequence)],
            dim=1,
        )
        shared_feature = self.shared_projection(trend_features)
        baseline = self.predictor(trend_features)

        scores = torch.einsum("bth,oh->bot", tokens, self.target_queries)
        scores = scores / math.sqrt(self.hidden_dim)
        attention = functional.softmax(scores, dim=-1)
        self.target_attention_weights = attention.detach()
        target_tokens = torch.einsum("bot,bth->boh", attention, tokens)
        target_features = self.target_projection(target_tokens)

        residual = torch.cat(
            [
                head(torch.cat([shared_feature, target_features[:, index]], dim=1))
                for index, head in enumerate(self.task_heads)
            ],
            dim=1,
        )
        gates = torch.sigmoid(self.residual_gates).view(1, -1)
        return baseline + gates * residual


def high_concentration_weighted_mse(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    tail_weight: float = DEFAULT_TAIL_WEIGHT,
    tail_threshold: float = DEFAULT_TAIL_THRESHOLD,
    max_sample_weight: float = DEFAULT_MAX_SAMPLE_WEIGHT,
    yellow_loss_weight: float = DEFAULT_YELLOW_LOSS_WEIGHT,
) -> torch.Tensor:
    """计算可控的目标加权 MSE；默认值等价于普通 MSE。"""
    if prediction.shape != targets.shape:
        raise ValueError("prediction and targets must have identical shapes")
    if tail_weight < 0 or not np.isfinite(tail_weight):
        raise ValueError("tail_weight must be finite and non-negative")
    if not np.isfinite(tail_threshold):
        raise ValueError("tail_threshold must be finite")
    if max_sample_weight < 1 or not np.isfinite(max_sample_weight):
        raise ValueError("max_sample_weight must be finite and at least 1")
    if yellow_loss_weight <= 0 or not np.isfinite(yellow_loss_weight):
        raise ValueError("yellow_loss_weight must be finite and positive")

    weights = 1.0 + tail_weight * functional.relu(targets - tail_threshold)
    weights = weights.clamp(max=max_sample_weight)
    if targets.shape[1] >= 2:
        target_weights = torch.ones(targets.shape[1], device=targets.device)
        target_weights[1] = yellow_loss_weight
        weights = weights * target_weights.view(1, -1)
    return (weights * (prediction - targets).square()).mean()


def train_ta_lsttn_model(
    model: TA_LSTTN,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LEARNING_RATE,
    device: torch.device | str = "cpu",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    patience: int = DEFAULT_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    lr_patience: int = DEFAULT_LR_PATIENCE,
    lr_factor: float = DEFAULT_LR_FACTOR,
    min_lr: float = DEFAULT_MIN_LR,
    tail_weight: float = DEFAULT_TAIL_WEIGHT,
    tail_threshold: float = DEFAULT_TAIL_THRESHOLD,
    max_sample_weight: float = DEFAULT_MAX_SAMPLE_WEIGHT,
    yellow_loss_weight: float = DEFAULT_YELLOW_LOSS_WEIGHT,
    return_history: bool = False,
) -> TA_LSTTN | tuple[TA_LSTTN, dict[str, object]]:
    """训练 TA-LSTTN，并用未加权验证 MSE 选择与最终 RMSE 对齐的最佳模型。"""
    if epochs < 1 or patience < 1 or lr_patience < 1:
        raise ValueError("epochs, patience and lr_patience must be positive")
    if lr <= 0 or min_lr < 0 or min_lr > lr:
        raise ValueError("learning rates must satisfy 0 <= min_lr <= lr")
    if weight_decay < 0 or min_delta < 0 or grad_clip <= 0:
        raise ValueError("weight_decay/min_delta must be non-negative and grad_clip positive")
    if not 0 < lr_factor < 1:
        raise ValueError("lr_factor must be in the range (0, 1)")
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError("train_loader and validation_loader must not be empty")

    target_device = torch.device(device)
    model = model.to(target_device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
        min_lr=min_lr,
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: dict[str, object] = {
        "train_loss": [],
        "validation_loss": [],
        "validation_target_mse": [],
        "learning_rate": [],
        "best_epoch": 0,
    }

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_values = 0
        for features, targets in train_loader:
            features = features.to(target_device)
            targets = targets.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = high_concentration_weighted_mse(
                prediction,
                targets,
                tail_weight=tail_weight,
                tail_threshold=tail_threshold,
                max_sample_weight=max_sample_weight,
                yellow_loss_weight=yellow_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_loss_sum += loss.item() * targets.numel()
            train_values += targets.numel()
        train_loss = train_loss_sum / train_values

        model.eval()
        target_squared_error = torch.zeros(model.output_dim, device=target_device)
        validation_rows = 0
        with torch.no_grad():
            for features, targets in validation_loader:
                features = features.to(target_device)
                targets = targets.to(target_device)
                prediction = model(features)
                target_squared_error += (prediction - targets).square().sum(dim=0)
                validation_rows += targets.shape[0]
        target_mse = target_squared_error / validation_rows
        validation_loss = target_mse.mean().item()
        scheduler.step(validation_loss)

        history["train_loss"].append(train_loss)  # type: ignore[union-attr]
        history["validation_loss"].append(validation_loss)  # type: ignore[union-attr]
        history["validation_target_mse"].append(  # type: ignore[union-attr]
            target_mse.detach().cpu().tolist()
        )
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])  # type: ignore[union-attr]

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 20 == 0:
            target_text = ", ".join(
                f"{name}={value:.6f}"
                for name, value in zip(TARGET_NAMES, target_mse.tolist())
            )
            print(
                f"  Epoch {epoch:03d}: train_loss={train_loss:.6f}, "
                f"val_loss={validation_loss:.6f}, "
                f"lr={optimizer.param_groups[0]['lr']:.2e}; {target_text}"
            )
        if epochs_without_improvement >= patience:
            print(f"  早停：第 {epoch} 轮，最佳验证轮次为 {history['best_epoch']}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if return_history:
        return model, history
    return model


def average_replicate_predictions(
    predictions: np.ndarray,
    group_ids: np.ndarray,
) -> np.ndarray:
    """对同一测量组的预测取均值，并保持输入行顺序和形状。"""
    values = np.asarray(predictions, dtype=np.float64)
    groups = np.asarray(group_ids)
    if values.ndim != 2:
        raise ValueError("predictions must be a 2D array")
    if groups.ndim != 1 or len(groups) != len(values):
        raise ValueError("group_ids must be one-dimensional and match predictions")

    averaged = np.empty_like(values)
    for group in np.unique(groups):
        rows = groups == group
        averaged[rows] = values[rows].mean(axis=0)
    return averaged


def run_ta_lsttn_experiment(
    patch_size: int = DEFAULT_PATCH_SIZE,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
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
    lr_patience: int = DEFAULT_LR_PATIENCE,
    lr_factor: float = DEFAULT_LR_FACTOR,
    min_lr: float = DEFAULT_MIN_LR,
    tail_weight: float = DEFAULT_TAIL_WEIGHT,
    tail_threshold: float = DEFAULT_TAIL_THRESHOLD,
    max_sample_weight: float = DEFAULT_MAX_SAMPLE_WEIGHT,
    yellow_loss_weight: float = DEFAULT_YELLOW_LOSS_WEIGHT,
    aggregate_replicates: bool = False,
    random_state: int = DEFAULT_RANDOM_STATE,
    device: str = "auto",
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """逐折训练 TA-LSTTN，并汇总无泄漏的外层测试预测。"""
    if patch_size < 1 or hidden_dim < 1 or nhead < 1 or hidden_dim % nhead != 0:
        raise ValueError("patch_size positive and hidden_dim divisible by nhead required")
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
    print(f"开始 TA-LSTTN 吸光度实验，设备: {target_device}")

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    cv_predictions: list[tuple[np.ndarray, np.ndarray]] = []
    histories: dict[int, dict[str, object]] = {}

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
        model = TA_LSTTN(
            input_dim=fold["X_train"].shape[1],
            output_dim=fold["y_train"].shape[1],
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"训练第 {fold_number}/{len(folds)} 折 TA-LSTTN "
            f"（train={len(train_rows)}，validation={len(validation_rows)} 行，"
            f"参数量={parameter_count:,}）..."
        )
        model, history = train_ta_lsttn_model(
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
            lr_patience=lr_patience,
            lr_factor=lr_factor,
            min_lr=min_lr,
            tail_weight=tail_weight,
            tail_threshold=tail_threshold,
            max_sample_weight=max_sample_weight,
            yellow_loss_weight=yellow_loss_weight,
            return_history=True,
        )
        histories[fold_number] = history

        test_tensor = torch.as_tensor(fold["X_test"], dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(test_tensor.to(target_device)).cpu().numpy()
        y_pred_orig = fold["scaler_y"].inverse_transform(y_pred_scaled)
        if aggregate_replicates:
            y_pred_orig = average_replicate_predictions(
                y_pred_orig,
                fold["test_group_ids"],
            )
        y_test_orig = fold["y_test_orig"]
        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        all_groups.append(fold["test_group_ids"])
        cv_predictions.append((y_test_orig, y_pred_orig))

        prefix = f"ta_lsttn_fold_{fold_number}"
        torch.save(model.state_dict(), model_dir / f"{prefix}.pth")
        joblib.dump(fold["scaler_X"], model_dir / f"{prefix}_scaler_X.pkl")
        joblib.dump(fold["scaler_y"], model_dir / f"{prefix}_scaler_y.pkl")

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_groups)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="TA-LSTTN Absorbance (5-fold CV)",
        cv_predictions=cv_predictions,
    )
    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="TA-LSTTN Absorbance (5-fold CV)",
        save_path=results_dir / "ta_lsttn_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "ta_lsttn_predictions.xlsx",
        )
    except ImportError as exc:
        import pandas as pd

        fallback = results_dir / "ta_lsttn_predictions.csv"
        pd.DataFrame(
            _prediction_csv_data(y_true, y_pred, prediction_groups)
        ).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    save_results_to_csv(
        metrics,
        "TA_LSTTN_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "patch_size": patch_size,
            "hidden_dim": hidden_dim,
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
            "lr_patience": lr_patience,
            "lr_factor": lr_factor,
            "min_lr": min_lr,
            "tail_weight": tail_weight,
            "tail_threshold": tail_threshold,
            "max_sample_weight": max_sample_weight,
            "yellow_loss_weight": yellow_loss_weight,
            "aggregate_replicates": aggregate_replicates,
            "random_state": random_state,
            "device": str(target_device),
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
            "histories": histories,
        },
        model_dir / "ta_lsttn_config.pkl",
    )
    print("TA-LSTTN 吸光度实验完成")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--nhead", type=int, default=DEFAULT_NHEAD)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--lr-patience", type=int, default=DEFAULT_LR_PATIENCE)
    parser.add_argument("--lr-factor", type=float, default=DEFAULT_LR_FACTOR)
    parser.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    parser.add_argument("--tail-weight", type=float, default=DEFAULT_TAIL_WEIGHT)
    parser.add_argument("--tail-threshold", type=float, default=DEFAULT_TAIL_THRESHOLD)
    parser.add_argument(
        "--max-sample-weight",
        type=float,
        default=DEFAULT_MAX_SAMPLE_WEIGHT,
    )
    parser.add_argument(
        "--yellow-loss-weight",
        type=float,
        default=DEFAULT_YELLOW_LOSS_WEIGHT,
        help="黄色目标的训练损失权重，默认 1.0（普通 MSE）",
    )
    parser.add_argument(
        "--aggregate-replicates",
        action="store_true",
        dest="aggregate_replicates",
        help="对同一浓度组的 5 次重复测量预测取均值（默认关闭）",
    )
    parser.set_defaults(aggregate_replicates=False)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ta_lsttn_experiment(
        patch_size=args.patch_size,
        hidden_dim=args.hidden_dim,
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
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        min_lr=args.min_lr,
        tail_weight=args.tail_weight,
        tail_threshold=args.tail_threshold,
        max_sample_weight=args.max_sample_weight,
        yellow_loss_weight=args.yellow_loss_weight,
        aggregate_replicates=args.aggregate_replicates,
        random_state=args.random_state,
        device=args.device,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
