import ast
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))

import tensorflow as tf
from ensemble import TensorLSTMMLPWSB, TensorMLPWSB
from utils.constants import HYPERPARAMS_DIR, PROCESSED_DATA_DIR, SHAP_DIR, TARGETS, SEEDS

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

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

    df = df.dropna()
    return df


def find_best_wsb_model(ref_target="Residential", seeds=None):
    if seeds is None:
        seeds = SEEDS

    target_dir = HYPERPARAMS_DIR / ref_target
    if not target_dir.exists() or not any(target_dir.iterdir()):
        target_dir = HYPERPARAMS_DIR

    if not target_dir.exists():
        logger.warning(f"Target directory does not exist: {target_dir}")
        return None, None, None, None

    wsb_dirs = [d for d in target_dir.iterdir() if d.is_dir() and "WSB" in d.name and d.name not in TARGETS]

    best_fitness = float("inf")
    best_name = None
    best_seed = None
    best_record = None

    for d in wsb_dirs:
        for seed in seeds:
            f_list = list(d.glob(f"*SEED {seed}.csv"))
            if not f_list:
                continue
            df_seed = pd.read_csv(f_list[0], sep=";")
            min_idx = df_seed["fitness"].idxmin()
            fit = float(df_seed.loc[min_idx, "fitness"])
            if fit < best_fitness:
                best_fitness = fit
                best_name = d.name
                best_seed = seed
                best_record = df_seed.loc[min_idx].to_dict()

    if best_record is None:
        logger.warning("No valid WSB model record found.")
        return None, None, None, None

    raw_features = best_record.get("features", "[]")
    features = ast.literal_eval(raw_features) if isinstance(raw_features, str) else list(raw_features)

    logger.info(
        f"Selected Best WSB Model: {best_name} (from {ref_target}) | Seed: {best_seed} | "
        f"Best Fitness: {best_fitness:.4f} | Features: {len(features)}"
    )

    return best_name, best_seed, best_record, features


def build_wsb_model(model_name, params, n_inputs, random_state=42):
    if "LSTM" in model_name:
        return TensorLSTMMLPWSB(
            inputs=n_inputs,
            lstm_units=int(round(params["lstm_units"])),
            lstm_activation=str(params["lstm_activation"]),
            n_weak_mlps=int(round(params["n_weak_mlps"])),
            max_mlp_hidden=int(round(params["max_mlp_hidden"])),
            epochs=int(round(params["epochs"])),
            learning_rate=float(params["learning_rate"]),
            strong_weight=float(params["strong_weight"]),
            weak_weight=float(params["weak_weight"]),
            patches_ratio=float(params["patches_ratio"]),
            batch_size=32,
            random_state=random_state,
        )
    else:
        return TensorMLPWSB(
            inputs=n_inputs,
            mlp_strong_hidden=int(round(params["mlp_strong_hidden"])),
            mlp_strong_activation=str(params["mlp_strong_activation"]),
            n_weak_mlps=int(round(params["n_weak_mlps"])),
            max_mlp_hidden=int(round(params["max_mlp_hidden"])),
            epochs=int(round(params["epochs"])),
            learning_rate=float(params["learning_rate"]),
            strong_weight=float(params["strong_weight"]),
            weak_weight=float(params["weak_weight"]),
            patches_ratio=float(params["patches_ratio"]),
            batch_size=32,
            random_state=random_state,
        )


def run_model_explain(target="Residential", test_size=12, state="PR", evaluation_split=12):
    configure_gpu()
    target_file = PROCESSED_DATA_DIR / f"dataset_final_{target.lower()}.csv"
    df = load_dataset(target_file)

    model_name, best_seed, params, features = find_best_wsb_model(ref_target=target)
    if model_name is None:
        logger.warning(f"No WSB model found from reference target {target}. Skipping.")
        return None

    valid_features = [f for f in features if f in df.columns]

    df_state = df[df["State"] == state] if "State" in df.columns and state in df["State"].unique() else df
    train_df = df_state.iloc[:-test_size]
    test_df = df_state.iloc[-test_size:]

    x_train = train_df[valid_features]
    y_train = train_df[target]
    x_test = test_df[valid_features]

    logger.info(f"Training best WSB model {model_name} on {len(x_train)} samples for target {target} (state {state})...")
    model = build_wsb_model(model_name, params, n_inputs=len(valid_features), random_state=42)
    model.fit(x_train, y_train)

    logger.info("Calling explain() directly from the best WSB model...")
    shap_values, eval_data, feature_names = model.explain(
        x=x_test,
        evaluation_split=evaluation_split,
    )

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    summary_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = SHAP_DIR / f"{target}_best_wsb_shap_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"SHAP summary saved to: {summary_path}")

    return {
        "model": model,
        "model_name": model_name,
        "best_seed": best_seed,
        "shap_values": shap_values,
        "eval_data": eval_data,
        "feature_names": feature_names,
        "summary_df": summary_df,
    }


def main():
    for target in TARGETS:
        logger.info(f"=== Explaining best WSB model for Target: {target}  ===")
        run_model_explain(target=target)


if __name__ == "__main__":
    main()
