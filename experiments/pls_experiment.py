"""使用吸光度光谱和 PLS 回归预测红、黄、蓝染剂浓度。

输入数据每个测量组包含连续 5 行重复吸光度光谱。交叉验证按完整测量组
划分，避免同组重复测量同时出现在训练折和测试折中。

运行方式：
python "/home/shibin/VIS_Wood Dye_main/experiments/pls_experiment.py"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.cross_decomposition import PLSRegression

# 导入数据划分、评估、绘图和结果保存工具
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
DEFAULT_COMPONENTS = 10


def run_pls_experiment(
    n_components: int = DEFAULT_COMPONENTS,
    csv_path: str | os.PathLike[str] = DEFAULT_CSV_PATH,
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
) -> dict[str, dict[str, float]]:
    """训练每一折 PLS 模型，并汇总全部测试折的 out-of-fold 预测。"""
    # -------------------------------
    # 1. 加载按五次重复测量分组划分的吸光度数据
    # -------------------------------
    print("开始 PLS 实验...")
    csv_path = Path(csv_path).expanduser().resolve()
    folds = load_data(csv_path=csv_path)
    if n_components < 1:
        raise ValueError("n_components 必须为正整数")

    # 保存每折预测，后面用于总体指标、CV Std. 和 Excel 导出
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    cv_predictions: list[tuple[np.ndarray, np.ndarray]] = []
    all_group_ids: list[np.ndarray] = []
    model_dir = Path(model_dir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------
    # 2. 逐折训练 PLS 并预测测试集
    # -------------------------------
    for fold in folds:
        fold_number = fold["fold"]
        X_train = fold["X_train"]
        X_test = fold["X_test"]
        y_train = fold["y_train"]
        y_test_orig = fold["y_test_orig"]
        scaler_y = fold["scaler_y"]

        # PLS 潜变量数不能超过特征数和训练样本允许的上限
        max_components = min(X_train.shape[1], X_train.shape[0] - 1)
        if n_components > max_components:
            raise ValueError(
                f"第 {fold_number} 折 n_components={n_components} 超过上限 "
                f"{max_components}"
            )

        print(f"训练第 {fold_number}/5 折 PLS 模型...")
        pls = PLSRegression(n_components=n_components, max_iter=500)
        pls.fit(X_train, y_train)
        y_pred_scaled = pls.predict(X_test)
        y_pred_orig = scaler_y.inverse_transform(y_pred_scaled)

        all_true.append(y_test_orig)
        all_pred.append(y_pred_orig)
        cv_predictions.append((y_test_orig, y_pred_orig))
        all_group_ids.append(fold["test_group_ids"])

        # 每折独立保存模型和本折 scaler，预测新数据时保持数据处理一致
        joblib.dump(pls, model_dir / f"pls_fold_{fold_number}.pkl")
        joblib.dump(fold["scaler_X"], model_dir / f"pls_fold_{fold_number}_scaler_X.pkl")
        joblib.dump(fold["scaler_y"], model_dir / f"pls_fold_{fold_number}_scaler_y.pkl")

    # -------------------------------
    # 3. 汇总 out-of-fold 结果并计算评估指标
    # -------------------------------
    y_true = np.vstack(all_true)
    y_pred = np.vstack(all_pred)
    metrics = evaluate_model(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="PLS Absorbance (5-fold CV)",
        cv_predictions=cv_predictions,
    )

    # -------------------------------
    # 4. 绘图并保存每组浓度的真实值和预测值
    # -------------------------------
    prediction_groups = np.concatenate(all_group_ids)
    plot_predictions(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        model_name="PLS Absorbance (5-fold CV)",
        save_path=results_dir / "pls_predictions.png",
        group_ids=prediction_groups,
    )
    try:
        save_predictions_to_excel(
            y_true,
            y_pred,
            target_names=TARGET_NAMES,
            group_ids=prediction_groups,
            output_path=results_dir / "pls_predictions.xlsx",
        )
    except ImportError as exc:
        # 当前环境未安装 Excel 写入引擎时，保留同内容 CSV，避免实验中断。
        fallback = results_dir / "pls_predictions.csv"
        prediction_data = {
            "ConcentrationGroup": prediction_groups,
        }
        for index, name in enumerate(TARGET_NAMES):
            prediction_data[f"{name}_True"] = y_true[:, index]
            prediction_data[f"{name}_Pred"] = y_pred[:, index]
        import pandas as pd

        pd.DataFrame(prediction_data).to_csv(fallback, index=False)
        print(f"警告：{exc}")
        print(f"已将预测结果保存为 CSV: {fallback}")

    # -------------------------------
    # 5. 保存汇总指标和模型配置
    # -------------------------------
    save_results_to_csv(metrics, "PLS_Absorbance", results_dir / "comparison.csv")
    joblib.dump(
        {
            "n_components": n_components,
            "input_csv": str(csv_path),
            "group_size": folds[0]["group_size"],
            "spectrum_columns": folds[0]["spectrum_columns"],
            "target_names": TARGET_NAMES,
        },
        model_dir / "pls_config.pkl",
    )

    print("PLS 实验完成")
    print(f"模型已保存到: {model_dir}")
    print(f"结果已保存到: {results_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """解析吸光度 CSV、PLS 潜变量数及输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--n-components", type=int, default=DEFAULT_COMPONENTS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pls_experiment(
        n_components=args.n_components,
        csv_path=args.input_csv,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
    )
