"""
src/finetune/finetune.py
------------------------
Fine-tune the pretrained SolarLSTM model on local plant data (data/processed/plant_features.csv).

Key Capabilities:
  1. Load weights from models/pretrained_lstm.pt
  2. Adapt at a lower learning rate (~1/10th of pretraining LR, e.g. 1e-4)
  3. Optional layer freezing (--freeze-early-layers) to keep low-level temporal features intact
  4. Strictly chronological split (Train -> Val -> Held-out Test) with NO shuffling
  5. Early stopping on validation loss with configurable patience
  6. Save checkpoint to models/finetuned_lstm.pt and export training curves to models/finetune_history.json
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


def finetune_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    pretrained_path: Path,
    output_path: Path,
    freeze_early_layers: bool = False,
    lr: float = 1e-4,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
    seq_len: int = 24,
    seed: int = 42,
) -> Dict:
    """
    Fine-tune pretrained LSTM on local plant data with early stopping.

    Returns:
        dict containing training history and validation metrics.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[finetune] Running on device: {device}")

    # -- Load Pretrained Checkpoint -------------------------------------------
    if not pretrained_path.exists():
        raise FileNotFoundError(
            f"Pretrained model checkpoint not found at: {pretrained_path}\n"
            f"Please run pretraining first: python src/pretrain/train_pretrain.py"
        )

    print(f"[finetune] Loading pretrained checkpoint: {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location=device, weights_only=False)
    hyperparams = checkpoint.get("hyperparams", {})

    hidden_size = hyperparams.get("hidden_size", 128)
    num_layers = hyperparams.get("num_layers", 2)
    dropout = hyperparams.get("dropout", 0.3)
    ckpt_feature_cols = checkpoint.get("feature_cols")
    if ckpt_feature_cols:
        # Verify columns exist in plant data
        missing = [c for c in ckpt_feature_cols if c not in train_df.columns]
        if not missing:
            feature_cols = ckpt_feature_cols
        else:
            print(f"[finetune] Warning: missing checkpoint feature cols in plant data: {missing}")

    n_features = len(feature_cols)
    print(
        f"[finetune] Architecture: features={n_features}, hidden={hidden_size}, "
        f"layers={num_layers}, seq_len={seq_len}, dropout={dropout}"
    )

    # -- Build Model & Load Weights -------------------------------------------
    model = build_solar_lstm(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    # Load weights from state_dict
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    print("[finetune] Successfully transferred pretrained weights into SolarLSTM.")

    # -- Freeze Layers if requested -------------------------------------------
    freeze_stats = model.freeze_early_layers(freeze=freeze_early_layers)
    if freeze_early_layers:
        print(
            f"[finetune] Layer freezing ENABLED: "
            f"Frozen={freeze_stats['frozen_params']:,} | "
            f"Trainable={freeze_stats['trainable_params']:,} | "
            f"Total={freeze_stats['total_params']:,}"
        )
    else:
        print(
            f"[finetune] Full model fine-tuning (all {freeze_stats['trainable_params']:,} parameters active)."
        )

    # -- Build Datasets & DataLoaders (Temporal order preserved) ---------------
    train_ds = SolarSequenceDataset(train_df, feature_cols, TARGET_COL, seq_len)
    val_ds = SolarSequenceDataset(val_df, feature_cols, TARGET_COL, seq_len)

    print(
        f"[finetune] Dataset sequences -> Train: {len(train_ds):,} | Val: {len(val_ds):,}"
    )
    if len(train_ds) == 0:
        raise ValueError("Train dataset has 0 sequences. Please verify dataset length and seq_len.")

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
    # Only optimize parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.MSELoss()

    # Smooth LR decay over fine-tuning epochs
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
        # 1. Training step
        model.train()
        train_losses = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()

            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # 2. Validation step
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
            print(f"\n[finetune] Early stopping triggered after {epoch} epochs (Best epoch: {best_epoch}).")
            break

    elapsed = time.time() - start_time
    print("-" * 75)
    print(f"[finetune] Training finished in {elapsed:.1f}s. Best Epoch: {best_epoch} (Val MSE: {best_val_loss:.6f})")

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

    print(f"\n[finetune] Best Validation Metrics:")
    print(f"  RMSE: {val_metrics['rmse']:.6f}")
    print(f"  MAE : {val_metrics['mae']:.6f}")
    if not np.isnan(val_metrics.get("mape", float("nan"))):
        print(f"  MAPE: {val_metrics['mape']:.2f}%")

    # -- Save Finetuned Checkpoint --------------------------------------------
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    finetuned_checkpoint = {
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
        "finetune_config": {
            "lr": lr,
            "freeze_early_layers": freeze_early_layers,
            "batch_size": batch_size,
            "patience": patience,
            "epochs_trained": len(history["train_loss"]),
            "pretrained_source": str(pretrained_path),
            "seed": seed,
        },
    }
    torch.save(finetuned_checkpoint, output_path)
    print(f"[finetune] Saved finetuned model -> {output_path}")

    # Export training curves history to JSON
    history_path = output_path.parent / "finetune_history.json"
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
    print(f"[finetune] Saved training curves -> {history_path}")

    return {
        "history": history,
        "val_metrics": val_metrics,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


def main() -> None:
    # Ensure UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Fine-tune pretrained SolarLSTM on local plant data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="data/processed/plant_features.csv", help="Path to local plant features CSV")
    p.add_argument("--pretrained-model", default="models/pretrained_lstm.pt", help="Path to pretrained model")
    p.add_argument("--output-model", default="models/finetuned_lstm.pt", help="Output path for finetuned model")
    p.add_argument("--lr", type=float, default=1e-4, help="Fine-tuning learning rate (default ~1/10th of pretrain LR)")
    p.add_argument("--freeze-early-layers", action="store_true", help="Freeze input norm & first LSTM layer")
    p.add_argument("--epochs", type=int, default=50, help="Max fine-tuning epochs")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size")
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    p.add_argument("--test-frac", type=float, default=0.20, help="Fraction of data reserved for held-out test set")
    p.add_argument("--val-frac", type=float, default=0.15, help="Fraction of non-test data used for validation")
    p.add_argument("--seq-len", type=int, default=24, help="Sequence length in hours")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = p.parse_args()

    print("=" * 75)
    print("  SolarSense - Stage 1: Fine-Tuning Pretrained Model")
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

    # 3. Fine-tuning execution
    finetune_lstm(
        train_df=train_df,
        val_df=val_df,
        feature_cols=feature_cols,
        pretrained_path=Path(args.pretrained_model),
        output_path=Path(args.output_model),
        freeze_early_layers=args.freeze_early_layers,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seq_len=args.seq_len,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
