"""使用吸光度光谱和 XGBoost 预测红、黄、蓝染剂浓度。

输入文件默认是 ``data/absorbance_dataset.csv``，包含 253 个 ``Wave_*``
光谱特征和 3 个浓度标签。每个浓度组合有连续 5 行重复测量，数据划分由
``utils.load_data`` 按完整测量组完成，以避免重复测量在训练集和测试集之间泄漏。

增加命令行参数：树数量、树深度、学习率、采样比例、输入文件和输出目录。
支持直接运行和包方式导入
pip install xgboost

cd "/home/shibin/VIS_Wood Dye_main"
python experiments/xgboost_experiment.py
运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/xgboost_experiment.py"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.multioutput import MultiOutputRegressor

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
DEFAULT_N_ESTIMATORS = 50
DEFAULT_MAX_DEPTH = 4
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_SUBSAMPLE = 0.8
DEFAULT_COLSAMPLE_BYTREE = 0.8
DEFAULT_RANDOM_STATE = 42


def _validate_parameters(
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
) -> None:
    """校验 XGBoost 参数，尽早报告配置错误。"""
    if n_estimators < 1:
        raise ValueError("n_estimators must be a positive integer")
    if max_depth < 1:
        raise ValueError("max_depth must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    for name, value in (
        ("subsample", subsample),
        ("colsample_bytree", colsample_bytree),
    ):
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be greater than 0 and at most 1")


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


def run_xgboost_experiment(
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    subsample: float = DEFAULT_SUBSAMPLE,
    colsample_bytree: float = DEFAULT_COLSAMPLE_BYTREE,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """训练每一折 XGBoost 模型并汇总全部测试折的预测。"""
    _validate_parameters(
        n_estimators,
        max_depth,
        learning_rate,
        subsample,
        colsample_bytree,
    )

    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "XGBoost experiment requires the 'xgboost' package; "
            "install it with 'pip install xgboost' or "
            "'conda install -c conda-forge xgboost'."
        ) from exc

    print("开始 XGBoost 吸光度实验...")
    csv_path = Path(csv_path).expanduser().resolve()
    model_dir = Path(model_dir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    folds = load_data(csv_path=csv_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_group_ids: list[np.ndarray] = []
    cv_predictions: list[tuple[np.ndarray, np.ndarray]] = []

    xgb_params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "random_state": random_state,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "n_jobs": n_jobs,
    }

    for fold in folds:
        fold_number = fold["fold"]
        print(f"训练第 {fold_number}/{len(folds)} 折 XGBoost 模型...")
        model = MultiOutputRegressor(
            XGBRegressor(**xgb_params),
            # XGBoost 本身负责并行，避免多输出包装器嵌套并行。
            n_jobs=1,
        )
        model.fit(fold["X_train"], fold["y_train"])

        y_pred_scaled = model.predict(fold["X_test"])
        y_pred_orig = fold["scaler_y"].inverse_transform(y_pred_scaled)
        y_test_orig = fold["y_test_orig"]
        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        all_group_ids.append(fold["test_group_ids"])
        cv_predictions.append((y_test_orig, y_pred_orig))

        joblib.dump(model, model_dir / f"xgboost_fold_{fold_number}.pkl")
        joblib.dump(
            fold["scaler_X"], model_dir / f"xgboost_fold_{fold_number}_scaler_X.pkl"
        )
        joblib.dump(
            fold["scaler_y"], model_dir / f"xgboost_fold_{fold_number}_scaler_y.pkl"
        )

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_group_ids)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="XGBoost Absorbance (5-fold CV)",
        cv_predictions=cv_predictions,
    )

    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="XGBoost Absorbance (5-fold CV)",
        save_path=results_dir / "xgboost_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "xgboost_predictions.xlsx",
        )
    except ImportError as exc:
        # 没有 openpyxl/xlsxwriter 时仍保存完整的逐行预测结果。
        fallback = results_dir / "xgboost_predictions.csv"
        import pandas as pd

        pd.DataFrame(
            _prediction_csv_data(y_true, y_pred, prediction_groups)
        ).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    save_results_to_csv(
        metrics,
        "XGBoost_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "xgb_params": xgb_params,
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
        },
        model_dir / "xgboost_config.pkl",
    )

    print("XGBoost 吸光度实验完成")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、XGBoost 参数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--subsample", type=float, default=DEFAULT_SUBSAMPLE)
    parser.add_argument(
        "--colsample-bytree", type=float, default=DEFAULT_COLSAMPLE_BYTREE
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_xgboost_experiment(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
