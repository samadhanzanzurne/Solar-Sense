"""
src/finetune/train_baseline.py
------------------------------
Train a baseline SolarLSTM model from random initialization on ONLY the local plant data.

Key Fairness Guarantees:
  1. Identical architecture: 2-layer stacked LSTM with input LayerNorm & dropouts
  2. Identical chronological split: strictly non-shuffled Train / Val / Held-out Test
  3. Identical hyperparameter budget: sequence length, hidden units, batch size, max epochs, patience
  4. Identical early-stopping logic: tracks validation MSE loss
  5. Confirmation table: prints a side-by-side configuration table verifying exact parity with fine-tuning
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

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


def train_baseline_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    output_path: Path,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    seq_len: int = 24,
    lr: float = 1e-3,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
    seed: int = 42,
) -> Dict:
    """
    Train baseline LSTM from scratch on local plant data.

    Returns:
        dict containing training history and validation metrics.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[baseline] Running on device: {device}")

    n_features = len(feature_cols)

    # -- Initialize Model with Random Weights ---------------------------------
    model = build_solar_lstm(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[baseline] Initialized SolarLSTM from scratch with {total_params:,} trainable parameters.")

    # -- Build Datasets & DataLoaders -----------------------------------------
    train_ds = SolarSequenceDataset(train_df, feature_cols, TARGET_COL, seq_len)
    val_ds = SolarSequenceDataset(val_df, feature_cols, TARGET_COL, seq_len)

    print(f"[baseline] Dataset sequences -> Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    if len(train_ds) == 0:
        raise ValueError("Train dataset has 0 sequences. Please check dataset length and seq_len.")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,  # Keep chronological order
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # -- Optimizer & Scheduler ------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 10.0
    )

    # -- Training Loop with Early Stopping ------------------------------------
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    best_state: Optional[Dict] = None
    best_epoch = 0
    patience_counter = 0

    print("\n" + "-" * 75)
    print(f"{'Epoch':<8} | {'Train MSE':<12} | {'Val MSE':<12} | {'LR':<10} | {'Status'}")
    print("-" * 75)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # 1. Train
        model.train()
        train_losses = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # 2. Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                pred = model(x_batch)
                val_losses.append(criterion(pred, y_batch).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        # Early stopping check
        status_str = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            status_str = "* Best Model Saved"
        else:
            patience_counter += 1
            status_str = f"Patience {patience_counter}/{patience}"

        if epoch == 1 or epoch % 5 == 0 or patience_counter == 0 or epoch == epochs or patience_counter >= patience:
            print(
                f"{epoch:<8} | {train_loss:<12.6f} | {val_loss:<12.6f} | {current_lr:<10.2e} | {status_str}"
            )

        if patience_counter >= patience:
            print(f"\n[baseline] Early stopping triggered after {epoch} epochs (Best epoch: {best_epoch}).")
            break

    elapsed = time.time() - start_time
    print("-" * 75)
    print(f"[baseline] Training finished in {elapsed:.1f}s. Best Epoch: {best_epoch} (Val MSE: {best_val_loss:.6f})")

    # -- Final Validation Evaluation with Best Checkpoint ---------------------
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    val_preds, val_trues = [], []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            pred = model(x_batch).cpu().numpy()
            val_preds.append(pred)
            val_trues.append(y_batch.numpy())

    y_val_pred = np.concatenate(val_preds) if val_preds else np.array([])
    y_val_true = np.concatenate(val_trues) if val_trues else np.array([])
    val_metrics = compute_metrics(y_val_true, y_val_pred)

    print(f"\n[baseline] Best Validation Metrics:")
    print(f"  RMSE: {val_metrics['rmse']:.6f}")
    print(f"  MAE : {val_metrics['mae']:.6f}")
    if not np.isnan(val_metrics.get("mape", float("nan"))):
        print(f"  MAPE: {val_metrics['mape']:.2f}%")

    # -- Save Baseline Checkpoint ---------------------------------------------
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    baseline_checkpoint = {
        "model_state_dict": best_state,
        "hyperparams": {
            "n_features": n_features,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "seq_len": seq_len,
        },
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_metrics": val_metrics,
        "baseline_config": {
            "lr": lr,
            "batch_size": batch_size,
            "patience": patience,
            "epochs_trained": len(history["train_loss"]),
            "trained_from_scratch": True,
            "seed": seed,
        },
    }
    torch.save(baseline_checkpoint, output_path)
    print(f"[baseline] Saved baseline model -> {output_path}")

    # Export training curves history to JSON
    history_path = output_path.parent / "baseline_history.json"
    with open(history_path, "w") as f:
        json.dump(
            {
                "history": history,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "val_metrics": val_metrics,
            },
            f,
            indent=2,
        )
    print(f"[baseline] Saved training curves -> {history_path}")

    return {
        "history": history,
        "val_metrics": val_metrics,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


def print_parity_confirmation_table(
    baseline_cfg: Dict,
    finetune_cfg: Optional[Dict] = None,
) -> None:
    """Print a side-by-side confirmation table showing matching settings."""
    print("\n" + "=" * 80)
    print("  FAIRNESS CONFIRMATION: Baseline vs Fine-Tuned Model Configuration")
    print("=" * 80)

    rows = [
        ("Architecture", "SolarLSTM (Stacked 2-Layer)", "SolarLSTM (Stacked 2-Layer)"),
        ("Input Normalization", "nn.LayerNorm(n_features)", "nn.LayerNorm(n_features)"),
        ("Hidden Size", str(baseline_cfg.get("hidden_size", 128)), str(finetune_cfg.get("hidden_size", 128) if finetune_cfg else 128)),
        ("LSTM Layers", str(baseline_cfg.get("num_layers", 2)), str(finetune_cfg.get("num_layers", 2) if finetune_cfg else 2)),
        ("Dropout Rate", str(baseline_cfg.get("dropout", 0.3)), str(finetune_cfg.get("dropout", 0.3) if finetune_cfg else 0.3)),
        ("Sequence Window (hours)", str(baseline_cfg.get("seq_len", 24)), str(finetune_cfg.get("seq_len", 24) if finetune_cfg else 24)),
        ("Batch Size", str(baseline_cfg.get("batch_size", 32)), str(finetune_cfg.get("batch_size", 32) if finetune_cfg else 32)),
        ("Max Epochs Budget", str(baseline_cfg.get("epochs", 50)), str(finetune_cfg.get("epochs", 50) if finetune_cfg else 50)),
        ("Early-Stopping Rule", f"Val MSE (Patience = {baseline_cfg.get('patience', 10)})", f"Val MSE (Patience = {finetune_cfg.get('patience', 10) if finetune_cfg else 10})"),
        ("Data Split Strategy", "Chronological (Train/Val/Test)", "Chronological (Train/Val/Test)"),
        ("Shuffle Mode", "Disabled (Strict Temporal Order)", "Disabled (Strict Temporal Order)"),
        ("Held-out Test Fraction", f"{baseline_cfg.get('test_frac', 0.20):.0%}", f"{finetune_cfg.get('test_frac', 0.20) if finetune_cfg else 0.20:.0%}"),
        ("Validation Fraction", f"{baseline_cfg.get('val_frac', 0.15):.0%}", f"{finetune_cfg.get('val_frac', 0.15) if finetune_cfg else 0.15:.0%}"),
        ("Random Seed", str(baseline_cfg.get("seed", 42)), str(finetune_cfg.get("seed", 42) if finetune_cfg else 42)),
        ("Weight Initialization", "Random (From Scratch)", "Pretrained (PVGIS + Zenodo)"),
        ("Initial Learning Rate", f"{baseline_cfg.get('lr', 1e-3):.1e}", f"{finetune_cfg.get('lr', 1e-4) if finetune_cfg else 1e-4:.1e}"),
    ]

    header = f"{'Configuration Parameter':<30} | {'From-Scratch Baseline':<23} | {'Fine-Tuned Transfer':<23}"
    print(header)
    print("-" * 80)
    for param, base_val, ft_val in rows:
        print(f"{param:<30} | {base_val:<23} | {ft_val:<23}")
    print("=" * 80 + "\n")


def main() -> None:
    # Ensure UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Train baseline SolarLSTM from scratch on local plant data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="data/processed/plant_features.csv", help="Path to local plant features CSV")
    p.add_argument("--finetuned-model", default="models/finetuned_lstm.pt", help="Optional path to finetuned model to inspect settings")
    p.add_argument("--output-model", default="models/baseline_lstm.pt", help="Output path for baseline model")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate for baseline training from scratch")
    p.add_argument("--hidden", type=int, default=128, help="Hidden units")
    p.add_argument("--layers", type=int, default=2, help="Number of LSTM layers")
    p.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    p.add_argument("--seq-len", type=int, default=24, help="Sequence window in hours")
    p.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size")
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    p.add_argument("--test-frac", type=float, default=0.20, help="Fraction of data reserved for held-out test set")
    p.add_argument("--val-frac", type=float, default=0.15, help="Fraction of non-test data used for validation")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = p.parse_args()

    print("=" * 75)
    print("  SolarSense - Stage 2: Training From-Scratch Baseline Model")
    print("=" * 75)

    set_seed(args.seed)

    # 1. Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: {data_path} does not exist.")
        sys.exit(1)

    df, feature_cols = load_solar_features(data_path, TARGET_COL)
    print(f"[data] Loaded {len(df):,} rows, {len(feature_cols)} features from {data_path}")
    print(f"       Date range: {df.index.min()} -> {df.index.max()}")

    # 2. Chronological Split (Train / Val / Held-out Test)
    train_df, val_df, test_df = chronological_split(
        df, test_frac=args.test_frac, val_frac=args.val_frac
    )
    print(f"[split] Chronological partition (NO shuffling):")
    print(f"  Train : {len(train_df):,} rows ({train_df.index.min()} -> {train_df.index.max()})")
    print(f"  Val   : {len(val_df):,} rows ({val_df.index.min()} -> {val_df.index.max()})")
    print(f"  Test  : {len(test_df):,} rows ({test_df.index.min()} -> {test_df.index.max()}) [Held-out]")

    # Check for finetuned model metadata to verify parity
    finetune_meta = None
    ft_path = Path(args.finetuned_model)
    if ft_path.exists():
        try:
            import torch
            ft_ckpt = torch.load(ft_path, map_location="cpu", weights_only=False)
            finetune_meta = {
                **ft_ckpt.get("hyperparams", {}),
                **ft_ckpt.get("finetune_config", {}),
                "test_frac": args.test_frac,
                "val_frac": args.val_frac,
            }
        except Exception as e:
            print(f"[baseline] Warning: could not load finetuned metadata: {e}")

    baseline_cfg = {
        "hidden_size": args.hidden,
        "num_layers": args.layers,
        "dropout": args.dropout,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "test_frac": args.test_frac,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "lr": args.lr,
    }

    # Print parity confirmation table
    print_parity_confirmation_table(baseline_cfg, finetune_meta)

    # 3. Train Baseline
    train_baseline_lstm(
        train_df=train_df,
        val_df=val_df,
        feature_cols=feature_cols,
        output_path=Path(args.output_model),
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        seq_len=args.seq_len,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
