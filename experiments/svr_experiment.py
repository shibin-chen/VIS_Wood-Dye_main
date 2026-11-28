"""使用吸光度光谱和 RBF-SVR 预测红、黄、蓝染剂浓度。

吸光度数据每个测量组包含连续 5 行重复测量。外层交叉验证和内层超参数
搜索都按完整测量组划分，避免同组重复测量跨训练集和验证集泄漏。外层 5 折交叉验证按组划分,内层超参数搜索使用 GroupKFold.
随机抽样改为固定种子，并且只抽取完整测量组.
由于RBF-SVR 在全量数据上的计算成本很高，默认从每个外层训练折抽取 40 个完整默认每折使用 40 组、共 200 行数据进行 RBF-SVR 搜索和拟合
测量组（200 行）进行搜索和拟合；抽样由 ``random_state`` 固定且可调整。

最佳参数：C=10、gamma=0.001
Overall RMSE：5.1538 mg/L
Overall R²：0.9423

运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/svr_experiment.py"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR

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
DEFAULT_C_VALUES = (1.0, 10.0, 100.0)
DEFAULT_GAMMA_VALUES: tuple[str | float, ...] = (
    "scale",
    "auto",
    0.001,
    0.01,
)
DEFAULT_SEARCH_GROUPS = 40
DEFAULT_INNER_SPLITS = 3
DEFAULT_RANDOM_STATE = 42


def _validate_c_values(c_values: Sequence[float]) -> list[float]:
    """返回经过校验的 SVR 惩罚参数候选值。"""
    values = [float(value) for value in c_values]
    if not values:
        raise ValueError("c_values must contain at least one value")
    if not np.isfinite(values).all() or any(value <= 0 for value in values):
        raise ValueError("All C values must be finite and positive")
    return values


def _validate_gamma_values(
    gamma_values: Sequence[str | float],
) -> list[str | float]:
    """将 gamma 候选值规范化为 SVR 接受的字符串或正数。"""
    values: list[str | float] = []
    for value in gamma_values:
        if isinstance(value, str) and value in {"scale", "auto"}:
            values.append(value)
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"gamma must be 'scale', 'auto' or a positive number, got {value!r}"
            ) from exc
        if not np.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError("Numeric gamma values must be finite and positive")
        values.append(numeric_value)
    if not values:
        raise ValueError("gamma_values must contain at least one value")
    return values


def _select_search_rows(
    group_ids: np.ndarray,
    max_groups: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """随机选择完整测量组，并返回其局部行索引和组编号。"""
    if max_groups < 1:
        raise ValueError("search_groups must be positive")
    unique_groups = np.unique(group_ids)
    selected_count = min(max_groups, len(unique_groups))
    selected_groups = np.sort(
        rng.choice(unique_groups, size=selected_count, replace=False)
    )
    selected_rows = np.flatnonzero(np.isin(group_ids, selected_groups))
    return selected_rows, selected_groups


def run_svr_experiment(
    c_values: Sequence[float] = DEFAULT_C_VALUES,
    gamma_values: Sequence[str | float] = DEFAULT_GAMMA_VALUES,
    search_groups: int = DEFAULT_SEARCH_GROUPS,
    inner_splits: int = DEFAULT_INNER_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int | None = -1,
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """执行按测量组划分的嵌套交叉验证并汇总 SVR 预测。"""
    print("开始 SVR 实验...")
    c_candidates = _validate_c_values(c_values)
    gamma_candidates = _validate_gamma_values(gamma_values)
    if inner_splits < 2:
        raise ValueError("inner_splits must be at least 2")
    if search_groups < inner_splits:
        raise ValueError(
            f"search_groups={search_groups} must be at least inner_splits={inner_splits}"
        )

    csv_path = Path(csv_path).expanduser().resolve()
    model_dir = Path(model_dir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    folds = load_data(csv_path=csv_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_state)
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_group_ids: list[np.ndarray] = []
    cv_predictions: list[tuple[np.ndarray, np.ndarray]] = []
    selected_group_counts: list[int] = []
    best_parameters: list[dict[str, object]] = []

    for fold in folds:
        fold_number = fold["fold"]
        train_group_ids = fold["train_group_ids"]
        search_rows, selected_groups = _select_search_rows(
            train_group_ids,
            max_groups=search_groups,
            rng=rng,
        )
        if len(selected_groups) < inner_splits:
            raise ValueError(
                f"Only {len(selected_groups)} search groups are available in fold "
                f"{fold_number}; need at least {inner_splits}"
            )

        print(
            f"训练第 {fold_number}/{len(folds)} 折 SVR 模型并搜索超参数 "
            f"（{len(selected_groups)} 组，{len(search_rows)} 行）..."
        )
        base_svr = SVR(kernel="rbf", cache_size=512)
        multi_svr = MultiOutputRegressor(base_svr, n_jobs=1)
        search = GridSearchCV(
            estimator=multi_svr,
            param_grid={
                "estimator__C": c_candidates,
                "estimator__gamma": gamma_candidates,
            },
            scoring="r2",
            cv=GroupKFold(n_splits=inner_splits),
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
        search.fit(
            fold["X_train"][search_rows],
            fold["y_train"][search_rows],
            groups=train_group_ids[search_rows],
        )

        best_svr = search.best_estimator_
        best_params = {
            key: value for key, value in search.best_params_.items()
        }
        best_parameters.append(best_params)
        selected_group_counts.append(len(selected_groups))
        print(f"  第 {fold_number} 折最佳参数: {best_params}")

        y_pred_scaled = best_svr.predict(fold["X_test"])
        y_pred_orig = fold["scaler_y"].inverse_transform(y_pred_scaled)
        y_test_orig = fold["y_test_orig"]
        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        all_group_ids.append(fold["test_group_ids"])
        cv_predictions.append((y_test_orig, y_pred_orig))

        joblib.dump(best_svr, model_dir / f"svr_fold_{fold_number}.pkl")
        joblib.dump(
            fold["scaler_X"],
            model_dir / f"svr_fold_{fold_number}_scaler_X.pkl",
        )
        joblib.dump(
            fold["scaler_y"],
            model_dir / f"svr_fold_{fold_number}_scaler_y.pkl",
        )

    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    prediction_groups = np.concatenate(all_group_ids)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="SVR Absorbance (grouped nested 5-fold CV)",
        cv_predictions=cv_predictions,
    )

    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="SVR Absorbance (grouped nested 5-fold CV)",
        save_path=results_dir / "svr_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "svr_predictions.xlsx",
        )
    except ImportError as exc:
        fallback = results_dir / "svr_predictions.csv"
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
        "SVR_Absorbance",
        results_dir / "comparison.csv",
    )
    joblib.dump(
        {
            "C_candidates": c_candidates,
            "gamma_candidates": gamma_candidates,
            "best_parameters": best_parameters,
            "selected_group_counts": selected_group_counts,
            "search_groups": search_groups,
            "inner_splits": inner_splits,
            "random_state": random_state,
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
        },
        model_dir / "svr_config.pkl",
    )

    print("SVR 实验完成")
    print(f"每折最佳参数: {best_parameters}")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、SVR 超参数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument(
        "--c-values",
        type=float,
        nargs="+",
        default=list(DEFAULT_C_VALUES),
    )
    parser.add_argument(
        "--gamma-values",
        nargs="+",
        default=[str(value) for value in DEFAULT_GAMMA_VALUES],
    )
    parser.add_argument("--search-groups", type=int, default=DEFAULT_SEARCH_GROUPS)
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_svr_experiment(
        c_values=args.c_values,
        gamma_values=args.gamma_values,
        search_groups=args.search_groups,
        inner_splits=args.inner_splits,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
