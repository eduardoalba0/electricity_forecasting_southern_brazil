import ast
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))

import tensorflow as tf
from ensemble import TensorLSTMMLPWSB, TensorMLPWSB
from utils.constants import HYPERPARAMS_DIR, PERFORMANCE_DIR, PROCESSED_DATA_DIR, TARGETS, SEEDS
from utils.measures import rrmse
from wrappers import LSTMWrapper, MLPWrapper

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

EVAL_HORIZONS = [1]
TEST_SIZE_MONTHS = 1


def configure_gpu():
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.experimental.enable_op_determinism()
        except RuntimeError:
            pass


def load_dataset(filepath=None):
    filepath = Path(filepath) if filepath is not None else (PROCESSED_DATA_DIR / "dataset_final_residential.csv")
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    df = pd.read_csv(filepath)
    if "Date" in df.columns:
        df = df.set_index("Date")

    return df


def find_best_hyperparameters(target="Residential", seeds=None):
    if seeds is None:
        seeds = SEEDS

    target_hyperparams_dir = HYPERPARAMS_DIR / target
    if not target_hyperparams_dir.exists() or not any(target_hyperparams_dir.iterdir()):
        target_hyperparams_dir = HYPERPARAMS_DIR

    if not target_hyperparams_dir.exists():
        logger.warning(f"Hyperparameters directory not found: {target_hyperparams_dir}")
        return {}

    best_models_info = {}

    for model_dir in sorted(target_hyperparams_dir.iterdir()):
        if not model_dir.is_dir() or model_dir.name in TARGETS:
            continue

        model_name = model_dir.name
        best_fitness = float("inf")
        best_record = None
        best_seed = None

        for seed in seeds:
            seed_files = list(model_dir.glob(f"*SEED {seed}.csv"))
            if not seed_files:
                continue

            seed_file = seed_files[0]
            try:
                df_seed = pd.read_csv(seed_file, sep=";")
                if "fitness" not in df_seed.columns or df_seed.empty:
                    continue

                min_idx = df_seed["fitness"].idxmin()
                min_fitness = float(df_seed.loc[min_idx, "fitness"])

                if min_fitness < best_fitness:
                    best_fitness = min_fitness
                    best_record = df_seed.loc[min_idx].to_dict()
                    best_seed = seed
            except Exception as e:
                logger.warning(f"Error reading {seed_file}: {e}")

        if best_record is not None:
            raw_features = best_record.get("features", "[]")
            features = ast.literal_eval(raw_features) if isinstance(raw_features, str) else list(raw_features)

            best_models_info[model_name] = {
                "model_name": model_name,
                "best_seed": best_seed,
                "best_fitness": best_fitness,
                "features": features,
                "n_features": len(features),
                "params": best_record,
            }
            logger.info(
                f"Found best solution for {model_name} (from {target}): Seed {best_seed} | "
                f"Fitness = {best_fitness:.4f} | Features = {len(features)}"
            )

    return best_models_info


def build_model(model_name, params, n_inputs, random_state=42, strong_weight=None, weak_weight=None):
    sw = float(params.get("strong_weight", 0.5)) if strong_weight is None else float(strong_weight)
    ww = float(params.get("weak_weight", 0.5)) if weak_weight is None else float(weak_weight)

    if "COA-LSTM-MLP-WSB-TF" in model_name:
        return TensorLSTMMLPWSB(
            inputs=n_inputs,
            lstm_units=int(round(params["lstm_units"])),
            lstm_activation=str(params["lstm_activation"]),
            n_weak_mlps=int(round(params["n_weak_mlps"])),
            max_mlp_hidden=int(round(params["max_mlp_hidden"])),
            epochs=int(round(params["epochs"])),
            learning_rate=float(params["learning_rate"]),
            strong_weight=sw,
            weak_weight=ww,
            patches_ratio=float(params["patches_ratio"]),
            batch_size=32,
            random_state=random_state,
        )
    elif "COA-MLP-WSB-TF" in model_name:
        return TensorMLPWSB(
            inputs=n_inputs,
            mlp_strong_hidden=int(round(params["mlp_strong_hidden"])),
            mlp_strong_activation=str(params["mlp_strong_activation"]),
            n_weak_mlps=int(round(params["n_weak_mlps"])),
            max_mlp_hidden=int(round(params["max_mlp_hidden"])),
            epochs=int(round(params["epochs"])),
            learning_rate=float(params["learning_rate"]),
            strong_weight=sw,
            weak_weight=ww,
            patches_ratio=float(params["patches_ratio"]),
            batch_size=32,
            random_state=random_state,
        )
    elif "COA-LSTM" in model_name:
        return LSTMWrapper(
            inputs=n_inputs,
            units=int(round(params["units"])),
            epochs=int(round(params["epochs"])),
            batch_size=32,
            lstm_activation=str(params["lstm_activation"]),
            learning_rate=float(params["learning_rate"]),
            random_state=random_state,
        )
    elif "COA-MLP" in model_name:
        return MLPWrapper(
            inputs=n_inputs,
            hidden_layers=int(round(params["hidden_layers"])),
            epochs=int(round(params["epochs"])),
            batch_size=32,
            hidden_activation=str(params["hidden_activation"]),
            learning_rate=float(params["learning_rate"]),
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def evaluate_sarimax(x_train, x_test, y_train, y_test, horizons):
    model = SARIMAX(
        y_train,
        exog=x_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 0, 12)
    )
    fit_res = model.fit(disp=False)
    max_h = max(horizons)

    all_preds = fit_res.forecast(steps=max_h, exog=x_test)

    results_by_h = {}
    for h in horizons:
        y_true = np.asarray(y_test[:h], dtype=float)
        y_pred = np.asarray(all_preds[:h], dtype=float)

        results_by_h[h] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "rrmse": float(rrmse(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        }
    return results_by_h


def run_model_evaluation(target="Residential", horizons=None, test_size=1, seeds=None):
    configure_gpu()
    if horizons is None:
        horizons = EVAL_HORIZONS
    if seeds is None:
        seeds = SEEDS

    target_file = PROCESSED_DATA_DIR / f"dataset_final_{target.lower()}.csv"
    df = load_dataset(target_file)
    all_features = [c for c in df.columns if c not in ["State", target]]
    exog_cols = [c for c in df.columns if c not in ["State", target] and "lag" not in c.lower()]
    logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns. Target={target} (using hyperparams from {target})")

    best_models = find_best_hyperparameters(target=target, seeds=seeds)
    if not best_models:
        logger.warning(f"No best models found for target {target}. Skipping.")
        return None, None, None

    states = df["State"].unique() if "State" in df.columns else [None]
    all_metrics = []
    forecast_records = []

    logger.info("Evaluating SARIMAX baseline...")
    for state in states:
        df_state = df[df["State"] == state] if state is not None else df

        train_df = df_state.iloc[:-test_size]
        test_df = df_state.iloc[-test_size:]

        train_y = train_df[target].values
        test_y = test_df[target].values

        x_train_sarimax = train_df[exog_cols].values
        x_test_sarimax = test_df[exog_cols].iloc[:max(horizons)].values

        start_fit = time.time()
        sarimax_res = evaluate_sarimax(
            x_train=x_train_sarimax,
            x_test=x_test_sarimax,
            y_train=train_y,
            y_test=test_y,
            horizons=horizons,
        )
        elapsed_fit = time.time() - start_fit

        for h in horizons:
            m = sarimax_res[h]
            all_metrics.append({
                "target": target,
                "model": "SARIMAX",
                "ablation": "Baseline",
                "state": state if state else "All",
                "horizon": h,
                "rrmse": m["rrmse"],
                "rmse": m["rmse"],
                "mae": float(mean_absolute_error(m["y_true"], m["y_pred"])),
                "mape": m["mape"],
                "fit_time_seconds": elapsed_fit,
                "predict_time_seconds": 0.0,
                "total_time_seconds": elapsed_fit,
                "n_features": len(exog_cols),
            })

    for model_name, info in best_models.items():
        logger.info(f"Evaluating {model_name} with ablations (Best Seed {info['best_seed']})...")
        params = info["params"]
        opt_features = info["features"]

        is_wsb = "WSB" in model_name

        if is_wsb:
            ablation_configs = [
                {
                    "name": "Default (With FS)",
                    "features": opt_features,
                    "strong_weight": params.get("strong_weight", 0.5),
                    "weak_weight": params.get("weak_weight", 0.5),
                },
                {
                    "name": "No FS",
                    "features": all_features,
                    "strong_weight": params.get("strong_weight", 0.5),
                    "weak_weight": params.get("weak_weight", 0.5),
                },
                {
                    "name": "Strong Only (w_weak=0)",
                    "features": opt_features,
                    "strong_weight": 1.0,
                    "weak_weight": 0.0,
                },
                {
                    "name": "Weak Only (w_strong=0)",
                    "features": opt_features,
                    "strong_weight": 0.0,
                    "weak_weight": 1.0,
                },
            ]
        else:
            ablation_configs = [
                {
                    "name": "Default (With FS)",
                    "features": opt_features,
                    "strong_weight": None,
                    "weak_weight": None,
                },
                {
                    "name": "No FS",
                    "features": all_features,
                    "strong_weight": None,
                    "weak_weight": None,
                },
            ]

        for abl in ablation_configs:
            abl_name = abl["name"]
            current_features = [f for f in abl["features"] if f in df.columns]

            for state in states:
                df_state = df[df["State"] == state] if state is not None else df
                train_df = df_state.iloc[:-test_size]
                test_df = df_state.iloc[-test_size:]

                x_train = train_df[current_features]
                y_train = train_df[target]
                x_test = test_df[current_features]
                y_test = test_df[target]

                model = build_model(
                    model_name=model_name,
                    params=params,
                    n_inputs=len(current_features),
                    random_state=42,
                    strong_weight=abl["strong_weight"],
                    weak_weight=abl["weak_weight"],
                )

                start_fit = time.time()
                model.fit(x_train, y_train)
                fit_time = time.time() - start_fit

                start_pred = time.time()
                max_h = max(horizons)
                preds_max = model.predict(x_test.iloc[:max_h], recursive=True)
                pred_time = time.time() - start_pred

                total_time = fit_time + pred_time

                for h in horizons:
                    y_true = np.asarray(y_test.iloc[:h], dtype=float)
                    y_pred = np.asarray(preds_max[:h], dtype=float)

                    all_metrics.append({
                        "target": target,
                        "model": model_name,
                        "ablation": abl_name,
                        "state": state if state else "All",
                        "horizon": h,
                        "rrmse": float(rrmse(y_true, y_pred)),
                        "rmse": float(root_mean_squared_error(y_true, y_pred)),
                        "mae": float(mean_absolute_error(y_true, y_pred)),
                        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
                        "fit_time_seconds": fit_time,
                        "predict_time_seconds": pred_time,
                        "total_time_seconds": total_time,
                        "n_features": len(current_features),
                    })

                    if h == max(horizons):
                        for step, (yt, yp) in enumerate(zip(y_true, y_pred), 1):
                            forecast_records.append({
                                "target": target,
                                "model": model_name,
                                "ablation": abl_name,
                                "state": state if state else "All",
                                "step": step,
                                "y_true": yt,
                                "y_pred": yp,
                            })

    df_metrics = pd.DataFrame(all_metrics)
    df_forecasts = pd.DataFrame(forecast_records)

    PERFORMANCE_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = PERFORMANCE_DIR / f"{target}_model_evaluation_metrics.csv"
    forecasts_path = PERFORMANCE_DIR / f"{target}_model_forecasts.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_forecasts.to_csv(forecasts_path, index=False)

    logger.info(f"Evaluation metrics saved to: {metrics_path}")
    logger.info(f"Forecasts saved to: {forecasts_path}")

    return df_metrics, df_forecasts, best_models


def main():
    all_target_metrics = []
    all_target_forecasts = []

    for target in TARGETS:
        logger.info(f"=== Running evaluation for Target: {target} ===")
        df_m, df_f, _ = run_model_evaluation(
            target=target,
            horizons=EVAL_HORIZONS,
            test_size=TEST_SIZE_MONTHS
        )
        if df_m is not None:
            all_target_metrics.append(df_m)
        if df_f is not None:
            all_target_forecasts.append(df_f)

    if all_target_metrics:
        combined_metrics = pd.concat(all_target_metrics, ignore_index=True)
        combined_metrics_path = PERFORMANCE_DIR / "all_targets_model_evaluation_metrics.csv"
        combined_metrics.to_csv(combined_metrics_path, index=False)
        logger.info(f"Combined metrics for all targets saved to: {combined_metrics_path}")

    if all_target_forecasts:
        combined_forecasts = pd.concat(all_target_forecasts, ignore_index=True)
        combined_forecasts_path = PERFORMANCE_DIR / "all_targets_model_forecasts.csv"
        combined_forecasts.to_csv(combined_forecasts_path, index=False)
        logger.info(f"Combined forecasts for all targets saved to: {combined_forecasts_path}")


if __name__ == "__main__":
    main()
