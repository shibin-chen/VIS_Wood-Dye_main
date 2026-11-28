"""VIS 木材染剂吸光度回归的交叉验证工具。

吸光度数据集中每个浓度组合包含连续 5 行重复测量，不再包含空白光谱行。
因此交叉验证必须以完整测量组为单位，不能将单独的重复行拆分到不同折中。

python "/home/shibin/VIS_Wood Dye_main/experiments/utils.py"
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


# -------------------------------
# 1. 默认路径和数据参数
# -------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "absorbance_dataset.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
SPECTRUM_PREFIX = "Wave_"
TARGET_NAMES = ["Red_mg_L", "Yellow_mg_L", "Blue_mg_L"]
EXPECTED_SPECTRUM_FEATURES = 253
GROUP_SIZE = 5
N_SPLITS = 5
RANDOM_STATE = 42


def _validate_columns(dataframe: pd.DataFrame) -> list[str]:
    """校验 VIS CSV 的列结构，并按文件顺序返回光谱列名。"""
    spectrum_columns = [
        column for column in dataframe.columns if column.startswith(SPECTRUM_PREFIX)
    ]
    if len(spectrum_columns) != EXPECTED_SPECTRUM_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_SPECTRUM_FEATURES} columns beginning with "
            f"{SPECTRUM_PREFIX!r}, found {len(spectrum_columns)}"
        )

    missing_targets = [name for name in TARGET_NAMES if name not in dataframe.columns]
    if missing_targets:
        raise ValueError(f"Missing target column(s): {', '.join(missing_targets)}")

    expected_columns = spectrum_columns + TARGET_NAMES
    unexpected = [
        column for column in dataframe.columns if column not in expected_columns
    ]
    if unexpected:
        raise ValueError(f"Unexpected column(s): {', '.join(unexpected)}")
    return spectrum_columns


def _concentration_groups(labels: np.ndarray) -> np.ndarray:
    """为每一行生成测量组编号，并检查每组的五行标签是否一致。"""
    if len(labels) % GROUP_SIZE != 0:
        raise ValueError(
            f"Dataset has {len(labels)} rows; expected a multiple of {GROUP_SIZE}"
        )

    groups = np.repeat(np.arange(len(labels) // GROUP_SIZE), GROUP_SIZE)
    reshaped = labels.reshape(-1, GROUP_SIZE, labels.shape[1])
    if not np.allclose(
        reshaped,
        reshaped[:, 0:1, :],
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("The five replicate labels in a group must be identical")
    return groups


def _iter_fold_indices(
    groups: np.ndarray,
    n_splits: int,
    random_state: int,
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """按完整浓度组进行打乱的 K 折划分，并返回训练、测试行索引。"""
    unique_groups = np.unique(groups)
    if n_splits < 2 or n_splits > len(unique_groups):
        raise ValueError(
            f"n_splits must be between 2 and {len(unique_groups)}, got {n_splits}"
        )

    # KFold 只处理测量组编号，因此同组的五次重复测量不会跨折分割。
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_group_positions, test_group_positions in splitter.split(unique_groups):
        train_groups = unique_groups[train_group_positions]
        test_groups = unique_groups[test_group_positions]
        train_rows = np.flatnonzero(np.isin(groups, train_groups))
        test_rows = np.flatnonzero(np.isin(groups, test_groups))
        yield train_rows, test_rows


def load_data(
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """读取数据并返回无数据泄漏的、按浓度组划分的交叉验证折。

    每个折字典包含标准化后的 ``X_train``、``X_test``、``y_train``、``y_test``，
    原始单位的 ``y_train_orig``、``y_test_orig``，已拟合的 ``scaler_X``、
    ``scaler_y``，以及训练/测试行索引和浓度组编号。每个 scaler 只使用该折的
    训练行拟合。
    """
    # -------------------------------
    # 2. 读取数据并按浓度组合划分 5 折
    # -------------------------------
    csv_path = Path(csv_path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Absorbance dataset not found: {csv_path}")

    print(f"Loading data: {csv_path}")
    dataframe = pd.read_csv(csv_path)
    # 提取 253 个光谱特征和红、黄、蓝三个浓度标签
    spectrum_columns = _validate_columns(dataframe)
    X = dataframe.loc[:, spectrum_columns].apply(pd.to_numeric, errors="raise").to_numpy(
        dtype=np.float64
    )
    y = dataframe.loc[:, TARGET_NAMES].apply(pd.to_numeric, errors="raise").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Input data contains missing or non-finite values")

    # 每 5 行作为一个完整测量组，避免重复测量跨折泄漏
    groups = _concentration_groups(y)
    folds: list[dict[str, Any]] = []
    for fold_number, (train_rows, test_rows) in enumerate(
        _iter_fold_indices(groups, n_splits, random_state), start=1
    ):
        # 仅使用训练集拟合 scaler，防止测试折信息泄漏到训练过程。
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_train = scaler_X.fit_transform(X[train_rows])
        X_test = scaler_X.transform(X[test_rows])
        y_train = scaler_y.fit_transform(y[train_rows])
        y_test = scaler_y.transform(y[test_rows])
        folds.append(
            {
                "fold": fold_number,
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "y_train_orig": y[train_rows],
                "y_test_orig": y[test_rows],
                "scaler_X": scaler_X,
                "scaler_y": scaler_y,
                "train_indices": train_rows,
                "test_indices": test_rows,
                "train_groups": np.unique(groups[train_rows]),
                "test_groups": np.unique(groups[test_rows]),
                "train_group_ids": groups[train_rows],
                "test_group_ids": groups[test_rows],
                "group_size": GROUP_SIZE,
                "spectrum_columns": spectrum_columns,
                "target_names": TARGET_NAMES.copy(),
            }
        )

    print(
        f"Data shape: X={X.shape}, y={y.shape}; "
        f"{len(np.unique(groups))} groups, {len(folds)} folds"
    )
    for fold in folds:
        print(
            f"  Fold {fold['fold']}: train={len(fold['train_indices'])}, "
            f"test={len(fold['test_indices'])} rows "
            f"({len(fold['test_groups'])} groups)"
        )
    return folds


def _as_2d(values: np.ndarray | Sequence[float]) -> np.ndarray:
    """将输入数组统一转换为二维浮点数组。"""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"Expected a 1D or 2D array, got shape {array.shape}")
    return array


def _metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """在原始浓度单位下计算一组回归指标。"""
    error = y_pred - y_true
    bias = float(np.mean(error))
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias Squared": float(bias**2),
        "Variance": float(np.var(error)),
    }


def _metrics_for_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """计算每个成分及整体指标，不包含交叉验证标准差列。"""
    metrics: dict[str, dict[str, float]] = {}
    for index, name in enumerate(target_names):
        metrics[name] = _metric_values(y_true[:, index], y_pred[:, index])
    metrics["Overall"] = _metric_values(y_true.ravel(), y_pred.ravel())
    return metrics


def evaluate_model(
    y_true: np.ndarray | Sequence[Sequence[float]],
    y_pred: np.ndarray | Sequence[Sequence[float]],
    target_names: Sequence[str] | None = None,
    scaler_y: StandardScaler | None = None,
    model_name: str = "Model",
    cv_predictions: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, dict[str, float]]:
    """计算 RMSE、MAE、R²、Bias²、Variance 和 CV Std.。

    如果传入 ``scaler_y``，则认为 ``y_true`` 和 ``y_pred`` 是标准化值，并在
    计算前还原为原始浓度单位。将每折的 ``(真实值, 预测值)`` 数组放入
    ``cv_predictions``，即可计算各指标在折之间的标准差。
    """
    # -------------------------------
    # 3. 计算回归评估指标
    # -------------------------------
    names = list(target_names or TARGET_NAMES)
    true_values = _as_2d(y_true)
    pred_values = _as_2d(y_pred)
    if true_values.shape != pred_values.shape:
        raise ValueError(
            f"y_true and y_pred shapes differ: {true_values.shape} vs {pred_values.shape}"
        )
    if true_values.shape[1] != len(names):
        raise ValueError(
            f"Expected {len(names)} targets, got {true_values.shape[1]} columns"
        )
    if scaler_y is not None:
        true_values = scaler_y.inverse_transform(true_values)
        pred_values = scaler_y.inverse_transform(pred_values)

    # 先计算整体指标，再根据各折结果计算 CV Std.
    metrics = _metrics_for_arrays(true_values, pred_values, names)
    fold_metrics: list[dict[str, dict[str, float]]] = []
    if cv_predictions is not None:
        for fold_true, fold_pred in cv_predictions:
            fold_true_values = _as_2d(fold_true)
            fold_pred_values = _as_2d(fold_pred)
            if scaler_y is not None:
                fold_true_values = scaler_y.inverse_transform(fold_true_values)
                fold_pred_values = scaler_y.inverse_transform(fold_pred_values)
            fold_metrics.append(
                _metrics_for_arrays(fold_true_values, fold_pred_values, names)
            )

    for name, values in metrics.items():
        if fold_metrics:
            cv_std_by_metric: dict[str, float] = {}
            for metric in ("RMSE", "MAE", "R2", "Bias Squared", "Variance"):
                cv_std_by_metric[metric] = float(
                    np.std([fold[name][metric] for fold in fold_metrics], ddof=0)
                )
                # 保留各指标对应的跨折标准差，供调用方和 CSV 导出使用。
                values[f"{metric} CV Std."] = cv_std_by_metric[metric]
            # 保留一个简洁的 CV Std. 字段，默认表示 RMSE 的跨折标准差。
            values["CV Std."] = cv_std_by_metric["RMSE"]
        else:
            values["CV Std."] = float("nan")

    print(f"{model_name} evaluation results:")
    print("-" * 90)
    for name, values in metrics.items():
        displayed = [
            f"{metric}={values[metric]:.6f}"
            for metric in ("RMSE", "MAE", "R2", "Bias Squared", "Variance")
        ]
        if fold_metrics:
            displayed.append(
                f"CV Std.(RMSE)={values['RMSE CV Std.']:.6f}"
            )
        print(f"  {name:12s}: " + ", ".join(displayed))
    print("-" * 90)
    return metrics


def _prediction_dataframe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str],
    group_ids: Sequence[int] | None = None,
) -> pd.DataFrame:
    rows: dict[str, Any] = {}
    if group_ids is not None:
        if len(group_ids) != len(y_true):
            raise ValueError("group_ids length must equal the number of predictions")
        rows["ConcentrationGroup"] = np.asarray(group_ids)
    for index, name in enumerate(target_names):
        rows[f"{name}_True"] = y_true[:, index]
        rows[f"{name}_Pred"] = y_pred[:, index]
    return pd.DataFrame(rows)


def save_predictions_to_excel(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str] | None = None,
    group_ids: Sequence[int] | None = None,
    output_path: str | os.PathLike[str] = DEFAULT_RESULTS_DIR / "predictions.xlsx",
    scaler_y: StandardScaler | None = None,
) -> pd.DataFrame:
    """将逐行真实浓度和预测浓度保存到 Excel 工作簿。"""
    # -------------------------------
    # 4. 保存逐样本真实值和预测值到 Excel
    # -------------------------------
    names = list(target_names or TARGET_NAMES)
    true_values = _as_2d(y_true)
    pred_values = _as_2d(y_pred)
    if true_values.shape != pred_values.shape:
        raise ValueError("y_true and y_pred must have identical shapes")
    if scaler_y is not None:
        true_values = scaler_y.inverse_transform(true_values)
        pred_values = scaler_y.inverse_transform(pred_values)

    dataframe = _prediction_dataframe(true_values, pred_values, names, group_ids)
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataframe.to_excel(output_path, index=False, sheet_name="Predictions")
    except ImportError as exc:
        raise ImportError(
            "Writing .xlsx requires openpyxl or xlsxwriter; install one of them "
            "or export the returned DataFrame with to_csv()."
        ) from exc
    print(f"Predictions Excel saved to {output_path}")
    return dataframe


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str] | None = None,
    model_name: str = "Model",
    save_path: str | os.PathLike[str] | None = None,
    group_ids: Sequence[int] | None = None,
    excel_path: str | os.PathLike[str] | None = None,
    scaler_y: StandardScaler | None = None,
) -> pd.DataFrame | None:
    """绘制真实值与预测值散点图，并可选地导出 Excel 结果。"""
    # -------------------------------
    # 5. 绘制真实值与预测值散点图
    # -------------------------------
    names = list(target_names or TARGET_NAMES)
    true_values = _as_2d(y_true)
    pred_values = _as_2d(y_pred)
    if true_values.shape != pred_values.shape:
        raise ValueError("y_true and y_pred must have identical shapes")
    if scaler_y is not None:
        true_values = scaler_y.inverse_transform(true_values)
        pred_values = scaler_y.inverse_transform(pred_values)
    if true_values.shape[1] != len(names):
        raise ValueError("target_names does not match prediction columns")

    figure, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5))
    axes = np.atleast_1d(axes)
    for index, (axis, name) in enumerate(zip(axes, names)):
        actual = true_values[:, index]
        predicted = pred_values[:, index]
        axis.scatter(actual, predicted, alpha=0.45, s=14)
        lower = min(actual.min(), predicted.min())
        upper = max(actual.max(), predicted.max())
        axis.plot([lower, upper], [lower, upper], "r--", linewidth=1)
        axis.set_xlabel("True value (mg/L)")
        axis.set_ylabel("Predicted value (mg/L)")
        axis.set_title(f"{name} (R²={r2_score(actual, predicted):.4f})")
        axis.grid(True, alpha=0.3)
    figure.suptitle(f"{model_name}: predictions vs. true values")
    figure.tight_layout()

    if save_path is not None:
        save_path = Path(save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Prediction plot saved to {save_path}")
    plt.close(figure)

    if excel_path is not None:
        return save_predictions_to_excel(
            true_values,
            pred_values,
            target_names=names,
            group_ids=group_ids,
            output_path=excel_path,
        )
    return None


def save_results_to_csv(
    metrics: dict[str, dict[str, float]],
    model_name: str,
    output_path: str | os.PathLike[str] = DEFAULT_RESULTS_DIR / "comparison.csv",
) -> None:
    """向 comparison.csv 追加一个模型的指标，不覆盖已有结果。"""
    # -------------------------------
    # 6. 将模型指标追加保存到 comparison.csv
    # -------------------------------
    row_data: dict[str, Any] = {"Model": model_name}
    for target, scores in metrics.items():
        for metric, value in scores.items():
            row_data[f"{target}_{metric}"] = value

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_dataframe = pd.DataFrame([row_data])
    if output_path.is_file():
        new_dataframe = pd.concat(
            [pd.read_csv(output_path), new_dataframe], ignore_index=True
        )
    new_dataframe.to_csv(output_path, index=False)
    print(f"Results appended to {output_path}")


if __name__ == "__main__":
    # 直接运行本文件时，仅显示可用工具函数，不执行模型训练。
    print("utils.py loaded: load_data, evaluate_model, plot_predictions available")
