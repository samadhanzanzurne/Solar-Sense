"""
src/evaluate/evaluate.py
------------------------
Evaluate and benchmark forecasting models on a strictly held-out chronological test set.

Models Evaluated:
  1. Fine-Tuned LSTM (Pretrained on public datasets + fine-tuned on plant data)
  2. Baseline LSTM (Trained from scratch on local plant data only)
  3. Pretrained LSTM (Zero-shot transfer without local fine-tuning, if available)
  4. Naive Persistence (Same hour yesterday baseline: gen_lag_1d)

Evaluation Metrics:
  - RMSE (Root Mean Squared Error) [Normalized & Real kWh]
  - MAE (Mean Absolute Error) [Normalized & Real kWh]
  - MAPE (%) (Mean Absolute Percentage Error on daylight hours)
  - Forecast Skill Score (1 - RMSE_model / RMSE_naive_persistence)
  - Headline Improvement: % reduction in RMSE of fine-tuned model relative to baseline

Output:
  - Formatted side-by-side comparative table to terminal
  - Exported results saved to data/processed/evaluation_results.csv
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed
from src.utils.model import (
    TARGET_COL,
    SolarSequenceDataset,
    build_solar_lstm,
    chronological_split,
    compute_metrics,
    load_solar_features,
)


def load_model_from_checkpoint(checkpoint_path: Path, device) -> Tuple[object, Dict, List[str]]:
    """Load SolarLSTM model, hyperparams, and feature columns from checkpoint."""
    import torch

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hyperparams = checkpoint.get("hyperparams", {})
    feature_cols = checkpoint.get("feature_cols", [])

    n_features = hyperparams.get("n_features", len(feature_cols))
    hidden_size = hyperparams.get("hidden_size", 128)
    num_layers = hyperparams.get("num_layers", 2)
    dropout = hyperparams.get("dropout", 0.3)

    model = build_solar_lstm(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    return model, hyperparams, feature_cols


def run_model_inference(
    model,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int,
    device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Run sliding window inference on test partition.

    Returns:
        (y_pred, y_true, timestamps)
    """
    import torch
    from torch.utils.data import DataLoader

    test_ds = SolarSequenceDataset(test_df, feature_cols, TARGET_COL, seq_len)
    if len(test_ds) == 0:
        raise ValueError(
            f"Test dataset has 0 sequences (test rows={len(test_df)}, seq_len={seq_len})."
        )

    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    preds, trues = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            out = model(x_batch).cpu().numpy()
            preds.append(out)
            trues.append(y_batch.numpy())

    y_pred = np.clip(np.concatenate(preds), 0.0, None)
    y_true = np.concatenate(trues)
    timestamps = pd.DatetimeIndex(test_ds.timestamps)

    return y_pred, y_true, timestamps


def evaluate_all(
    data_path: Path,
    finetuned_path: Path,
    baseline_path: Path,
    pretrained_path: Optional[Path] = None,
    plant_aligned_path: Optional[Path] = None,
    plant_capacity_kw: Optional[float] = None,
    output_csv: Path = Path("data/processed/evaluation_results.csv"),
    test_frac: float = 0.20,
    val_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Execute full evaluation suite across all candidate models on held-out test data.
    """
    import torch

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[eval] Running evaluation on device: {device}")

    # 1. Load Data
    df, feature_cols = load_solar_features(data_path, TARGET_COL)
    print(f"[eval] Loaded data: {len(df):,} total rows, {len(feature_cols)} features.")

    # Check for installed capacity or real kWh mapping
    capacity = plant_capacity_kw
    if plant_aligned_path and plant_aligned_path.exists():
        try:
            aligned_df = pd.read_csv(plant_aligned_path, index_col=0, parse_dates=True)
            if "installed_capacity_kw" in aligned_df.columns:
                capacity = float(aligned_df["installed_capacity_kw"].dropna().iloc[0])
            elif "generation_real_kwh" in aligned_df.columns and "generation_norm" in aligned_df.columns:
                # Infer capacity from ratio
                sub = aligned_df[aligned_df["generation_norm"] > 0.5]
                if len(sub) > 0:
                    ratio = sub["generation_real_kwh"] / sub["generation_norm"]
                    capacity = float(ratio.median())
        except Exception:
            pass

    if capacity:
        print(f"[eval] Plant capacity detected: {capacity:.1f} kW (enabling real kWh evaluation scale)")
    else:
        print("[eval] Plant capacity not specified - evaluation reported on normalized (0-1) scale.")

    # 2. Chronological Held-out Test Split
    _, _, test_df = chronological_split(df, test_frac=test_frac, val_frac=val_frac)
    print(f"[eval] Held-out Test Set (Strictly Chronological, NO Shuffle):")
    print(f"       Rows : {len(test_df):,}")
    print(f"       Range: {test_df.index.min()} -> {test_df.index.max()}\n")

    results_list: List[Dict] = []
    predictions_dict: Dict[str, np.ndarray] = {}

    # Sequence length default
    seq_len = 24

    # -- Baseline Model -------------------------------------------------------
    if baseline_path.exists():
        print(f"[eval] Evaluating Baseline LSTM: {baseline_path} ...")
        base_model, base_hp, base_fc = load_model_from_checkpoint(baseline_path, device)
        seq_len = base_hp.get("seq_len", seq_len)
        y_base_pred, y_true, timestamps = run_model_inference(
            base_model, test_df, base_fc or feature_cols, seq_len, device
        )
        predictions_dict["baseline"] = y_base_pred
        predictions_dict["y_true"] = y_true
    else:
        print(f"[eval] WARNING: Baseline model not found at {baseline_path}")
        y_base_pred, y_true, timestamps = None, None, None

    # -- Fine-Tuned Model -----------------------------------------------------
    if finetuned_path.exists():
        print(f"[eval] Evaluating Fine-Tuned LSTM: {finetuned_path} ...")
        ft_model, ft_hp, ft_fc = load_model_from_checkpoint(finetuned_path, device)
        seq_len = ft_hp.get("seq_len", seq_len)
        y_ft_pred, y_true_ft, _ = run_model_inference(
            ft_model, test_df, ft_fc or feature_cols, seq_len, device
        )
        predictions_dict["finetuned"] = y_ft_pred
        if y_true is None:
            y_true = y_true_ft
            predictions_dict["y_true"] = y_true
    else:
        print(f"[eval] WARNING: Fine-tuned model not found at {finetuned_path}")
        y_ft_pred = None

    # -- Pretrained Model (Zero-shot) -----------------------------------------
    y_pre_pred = None
    if pretrained_path and pretrained_path.exists():
        try:
            print(f"[eval] Evaluating Pretrained (Zero-Shot) LSTM: {pretrained_path} ...")
            pre_model, pre_hp, pre_fc = load_model_from_checkpoint(pretrained_path, device)
            y_pre_pred, _, _ = run_model_inference(
                pre_model, test_df, pre_fc or feature_cols, seq_len, device
            )
            predictions_dict["pretrained"] = y_pre_pred
        except Exception as e:
            print(f"[eval] Note: Pretrained zero-shot evaluation skipped ({e})")

    if y_true is None:
        raise RuntimeError("No model predictions could be generated. Ensure models are trained first.")

    # -- Naive Persistence Baseline ("Same Hour Yesterday") -------------------
    # We use gen_lag_1d column if present, or compute 24-step lag of generation_norm
    if "gen_lag_1d" in test_df.columns:
        y_persistence = test_df["gen_lag_1d"].values[seq_len:]
    else:
        # 24 hours back
        test_gen = test_df[TARGET_COL].values
        # Shifted by 24
        lag_24 = np.roll(test_gen, 24)
        y_persistence = lag_24[seq_len:]

    predictions_dict["persistence"] = y_persistence

    # -- Compute Metrics for All Models ---------------------------------------
    # 1. Naive Persistence Baseline
    naive_metrics = compute_metrics(y_true, y_persistence, y_persistence=y_persistence)
    results_list.append({
        "Model": "Naive Persistence (Yesterday)",
        "Type": "Heuristic Baseline",
        "RMSE_norm": naive_metrics["rmse"],
        "MAE_norm": naive_metrics["mae"],
        "MAPE_%": naive_metrics["mape"],
        "Skill_Score": 0.0,
        "RMSE_kWh": (naive_metrics["rmse"] * capacity) if capacity else np.nan,
        "MAE_kWh": (naive_metrics["mae"] * capacity) if capacity else np.nan,
    })

    # 2. Pretrained Zero-Shot (if available)
    if y_pre_pred is not None:
        pre_metrics = compute_metrics(y_true, y_pre_pred, y_persistence=y_persistence)
        results_list.append({
            "Model": "Pretrained LSTM (Zero-Shot)",
            "Type": "Public Transfer (No Plant Train)",
            "RMSE_norm": pre_metrics["rmse"],
            "MAE_norm": pre_metrics["mae"],
            "MAPE_%": pre_metrics["mape"],
            "Skill_Score": pre_metrics["skill_score"],
            "RMSE_kWh": (pre_metrics["rmse"] * capacity) if capacity else np.nan,
            "MAE_kWh": (pre_metrics["mae"] * capacity) if capacity else np.nan,
        })

    # 3. From-Scratch Baseline LSTM
    base_metrics = None
    if y_base_pred is not None:
        base_metrics = compute_metrics(y_true, y_base_pred, y_persistence=y_persistence)
        results_list.append({
            "Model": "Baseline LSTM (From Scratch)",
            "Type": "Local Plant Data Only",
            "RMSE_norm": base_metrics["rmse"],
            "MAE_norm": base_metrics["mae"],
            "MAPE_%": base_metrics["mape"],
            "Skill_Score": base_metrics["skill_score"],
            "RMSE_kWh": (base_metrics["rmse"] * capacity) if capacity else np.nan,
            "MAE_kWh": (base_metrics["mae"] * capacity) if capacity else np.nan,
        })

    # 4. Fine-Tuned LSTM
    ft_metrics = None
    if y_ft_pred is not None:
        ft_metrics = compute_metrics(y_true, y_ft_pred, y_persistence=y_persistence)
        results_list.append({
            "Model": "Fine-Tuned SolarLSTM",
            "Type": "Transfer Learning + Plant Adapt",
            "RMSE_norm": ft_metrics["rmse"],
            "MAE_norm": ft_metrics["mae"],
            "MAPE_%": ft_metrics["mape"],
            "Skill_Score": ft_metrics["skill_score"],
            "RMSE_kWh": (ft_metrics["rmse"] * capacity) if capacity else np.nan,
            "MAE_kWh": (ft_metrics["mae"] * capacity) if capacity else np.nan,
        })

    results_df = pd.DataFrame(results_list)

    # -- Calculate Headline Improvements --------------------------------------
    rmse_improvement_pct = None
    mae_improvement_pct = None
    if ft_metrics and base_metrics and base_metrics["rmse"] > 0:
        rmse_improvement_pct = (
            (base_metrics["rmse"] - ft_metrics["rmse"]) / base_metrics["rmse"]
        ) * 100.0
        mae_improvement_pct = (
            (base_metrics["mae"] - ft_metrics["mae"]) / base_metrics["mae"]
        ) * 100.0

    # -- Display Formatted Terminal Results -----------------------------------
    print("\n" + "=" * 90)
    print("  SOLARSENSE - HELD-OUT TEST EVALUATION RESULTS")
    print("=" * 90)

    col_fmt = "{:<30} | {:<11} | {:<11} | {:<10} | {:<12}"
    if capacity:
        col_fmt += " | {:<10} | {:<10}"
        print(col_fmt.format("Model", "RMSE (norm)", "MAE (norm)", "MAPE (%)", "Skill Score", "RMSE (kWh)", "MAE (kWh)"))
    else:
        print(col_fmt.format("Model", "RMSE (norm)", "MAE (norm)", "MAPE (%)", "Skill Score"))
    print("-" * 90)

    for _, row in results_df.iterrows():
        mape_str = f"{row['MAPE_%']:.2f}%" if not np.isnan(row["MAPE_%"]) else "N/A"
        skill_str = f"{row['Skill_Score']:+.4f}" if not np.isnan(row["Skill_Score"]) else "0.0000"
        if capacity:
            print(
                col_fmt.format(
                    row["Model"],
                    f"{row['RMSE_norm']:.5f}",
                    f"{row['MAE_norm']:.5f}",
                    mape_str,
                    skill_str,
                    f"{row['RMSE_kWh']:.2f}",
                    f"{row['MAE_kWh']:.2f}",
                )
            )
        else:
            print(
                col_fmt.format(
                    row["Model"],
                    f"{row['RMSE_norm']:.5f}",
                    f"{row['MAE_norm']:.5f}",
                    mape_str,
                    skill_str,
                )
            )

    print("=" * 90)

    # Print Headline Number
    if rmse_improvement_pct is not None:
        direction = "IMPROVEMENT" if rmse_improvement_pct >= 0 else "DEGRADATION"
        sign = "+" if rmse_improvement_pct >= 0 else ""
        print(f"\n  HEADLINE RESULT:")
        print(f"  >>> Fine-Tuned Transfer Model vs From-Scratch Baseline RMSE: {sign}{rmse_improvement_pct:.2f}% {direction} <<<")
        if mae_improvement_pct is not None:
            print(f"  >>> MAE Improvement: {sign}{mae_improvement_pct:.2f}% <<<")
        if ft_metrics and "skill_score" in ft_metrics:
            print(f"  >>> Fine-Tuned Forecast Skill Score: {ft_metrics['skill_score']:+.4f} vs Naive Persistence <<<")
    print("=" * 90 + "\n")

    # -- Export Results to CSV ------------------------------------------------
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_csv, index=False)
    print(f"[eval] Saved evaluation results CSV -> {output_csv}")

    # Also save companion JSON with predictions metadata
    json_path = output_csv.with_suffix(".json")
    summary_meta = {
        "test_rows": len(test_df),
        "test_range": [str(test_df.index.min()), str(test_df.index.max())],
        "plant_capacity_kw": capacity,
        "rmse_improvement_pct": rmse_improvement_pct,
        "mae_improvement_pct": mae_improvement_pct,
        "results": results_df.to_dict(orient="records"),
    }
    with open(json_path, "w") as f:
        json.dump(summary_meta, f, indent=2)
    print(f"[eval] Saved evaluation summary metadata -> {json_path}")

    return results_df


def main() -> None:
    # Ensure UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Evaluate fine-tuned and baseline models on held-out test data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="data/processed/plant_features.csv", help="Path to local plant features CSV")
    p.add_argument("--plant-aligned", default="data/processed/plant_aligned.csv", help="Path to plant_aligned.csv for capacity/real-kWh")
    p.add_argument("--finetuned-model", default="models/finetuned_lstm.pt", help="Path to fine-tuned model checkpoint")
    p.add_argument("--baseline-model", default="models/baseline_lstm.pt", help="Path to baseline model checkpoint")
    p.add_argument("--pretrained-model", default="models/pretrained_lstm.pt", help="Path to pretrained model checkpoint")
    p.add_argument("--plant-capacity", type=float, default=None, help="Plant capacity in kW for real-scale kWh metrics")
    p.add_argument("--output-csv", default="data/processed/evaluation_results.csv", help="Output path for evaluation CSV")
    p.add_argument("--test-frac", type=float, default=0.20, help="Fraction of data reserved for held-out test set")
    p.add_argument("--val-frac", type=float, default=0.15, help="Fraction of non-test data used for validation")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = p.parse_args()

    evaluate_all(
        data_path=Path(args.data),
        finetuned_path=Path(args.finetuned_model),
        baseline_path=Path(args.baseline_model),
        pretrained_path=Path(args.pretrained_model) if Path(args.pretrained_model).exists() else None,
        plant_aligned_path=Path(args.plant_aligned),
        plant_capacity_kw=args.plant_capacity,
        output_csv=Path(args.output_csv),
        test_frac=args.test_frac,
        val_frac=args.val_frac,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
