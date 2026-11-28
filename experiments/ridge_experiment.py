"""使用吸光度光谱和岭回归预测红、黄、蓝染剂浓度。

输入数据每个测量组包含连续 5 行重复吸光度光谱。外层交叉验证和内层
alpha 搜索都按完整测量组划分，避免同组重复测量跨训练集和验证集泄漏。

默认读取 data/absorbance_dataset.csv
每连续 5 行作为一个完整重复测量组
外层 5 折交叉验证按组划分
alpha 搜索改为内层 GroupKFold，避免同组重复测量数据泄漏
每折保存 Ridge 模型及对应的 X/y scaler
保存预测结果、预测图、指标和 ridge_config.pkl

每折最佳 alpha：0.1
总体 RMSE：1.9841 mg/L
总体 R²：0.9914

运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/ridge_experiment.py"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "experiments" / "models"
DEFAULT_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_INNER_SPLITS = 5


def _validate_alphas(alphas: Sequence[float]) -> list[float]:
    """返回经过校验的 Ridge alpha 候选值。"""
    values = [float(alpha) for alpha in alphas]
    if not values:
        raise ValueError("alphas must contain at least one value")
    if not np.isfinite(values).all() or any(alpha < 0 for alpha in values):
        raise ValueError("All alpha values must be finite and non-negative")
    return values


def run_ridge_experiment(
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    inner_splits: int = DEFAULT_INNER_SPLITS,
    n_jobs: int | None = -1,
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """执行分组嵌套交叉验证并汇总全部外层测试折预测。"""
    print("开始 Ridge 回归实验...")
    alpha_values = _validate_alphas(alphas)
    if inner_splits < 2:
        raise ValueError("inner_splits must be at least 2")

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
    best_alphas: list[float] = []

    # 每个外层训练折内部再次按完整测量组搜索 alpha。
    for fold in folds:
        fold_number = fold["fold"]
        train_group_ids = fold["train_group_ids"]
        train_group_count = len(np.unique(train_group_ids))
        if inner_splits > train_group_count:
            raise ValueError(
                f"inner_splits={inner_splits} exceeds the {train_group_count} "
                f"training groups in fold {fold_number}"
            )

        print(f"训练第 {fold_number}/{len(folds)} 折 Ridge 模型并搜索 alpha...")
        search = GridSearchCV(
            estimator=Ridge(),
            param_grid={"alpha": alpha_values},
            scoring="r2",
            cv=GroupKFold(n_splits=inner_splits),
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(
            fold["X_train"],
            fold["y_train"],
            groups=train_group_ids,
        )
        best_ridge = search.best_estimator_
        best_alpha = float(search.best_params_["alpha"])
        best_alphas.append(best_alpha)
        print(f"  第 {fold_number} 折最佳 alpha: {best_alpha:g}")

        y_pred_scaled = best_ridge.predict(fold["X_test"])
        y_pred_orig = fold["scaler_y"].inverse_transform(y_pred_scaled)
        y_test_orig = fold["y_test_orig"]

        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        all_group_ids.append(fold["test_group_ids"])
        cv_predictions.append((y_test_orig, y_pred_orig))

        joblib.dump(best_ridge, model_dir / f"ridge_fold_{fold_number}.pkl")
        joblib.dump(
            fold["scaler_X"],
            model_dir / f"ridge_fold_{fold_number}_scaler_X.pkl",
        )
        joblib.dump(
            fold["scaler_y"],
            model_dir / f"ridge_fold_{fold_number}_scaler_y.pkl",
        )

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_group_ids)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="Ridge Absorbance (nested 5-fold CV)",
        cv_predictions=cv_predictions,
    )

    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="Ridge Absorbance (nested 5-fold CV)",
        save_path=results_dir / "ridge_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "ridge_predictions.xlsx",
        )
    except ImportError as exc:
        fallback = results_dir / "ridge_predictions.csv"
        prediction_data: dict[str, np.ndarray] = {
            "ConcentrationGroup": prediction_groups,
        }
        for index, name in enumerate(TARGET_NAMES):
            prediction_data[f"{name}_True"] = y_true[:, index]
            prediction_data[f"{name}_Pred"] = y_pred[:, index]
        pd.DataFrame(prediction_data).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    save_results_to_csv(
        metrics,
        "Ridge_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "alpha_candidates": alpha_values,
            "best_alphas": best_alphas,
            "inner_splits": inner_splits,
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
        },
        model_dir / "ridge_config.pkl",
    )

    print("Ridge 回归实验完成")
    print(f"每折最佳 alpha: {best_alphas}")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、Ridge 搜索参数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_ALPHAS),
    )
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ridge_experiment(
        alphas=args.alphas,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
