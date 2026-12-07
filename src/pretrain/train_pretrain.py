"""
src/pretrain/train_pretrain.py
-------------------------------
Pretrain two solar generation forecasting architectures on the combined
PVGIS + Zenodo dataset (data/processed/pretrain_features.csv).

Architectures
-------------
1. Stacked 2-layer LSTM (PyTorch)
   - Sliding-window sequence dataset: W past hours -> predict next-hour generation_norm
   - Inter-layer dropout for regularisation (heterogeneous multi-source data)
   - Saves: models/pretrained_lstm.pt  (state_dict + metadata)

2. XGBoost regression
   - Same engineered features, tabular (no sequences)
   - Faster, fully explainable comparison baseline
   - Saves: models/pretrained_xgb.json

Both models share
-----------------
- set_seed() before any randomness
- Time-ordered 80/20 train/val split (NO shuffle - temporal data)
- Target: generation_norm  (capacity-normalised, 0-1)
- Metrics reported: RMSE and MAE on validation set

NaN handling
------------
pretrain_features.csv may have sparse interior NaNs in weather columns
(noted in features.py).  Strategy:
  1. Forward-fill (ffill) - sensible for slowly-varying weather signals
  2. Median-fill any remaining NaNs - avoids zero-fill artefacts
  3. Print an audit of how many values were imputed per column

Usage
-----
    # Train both (default)
    python src/pretrain/train_pretrain.py

    # LSTM only, custom hyperparams
    python src/pretrain/train_pretrain.py \\
        --epochs 100 --hidden 256 --seq-len 48 --dropout 0.3 --lr 5e-4

    # XGBoost only
    python src/pretrain/train_pretrain.py --skip-lstm

    # LSTM only
    python src/pretrain/train_pretrain.py --skip-xgb
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_COL = "generation_norm"

# Columns that are metadata / non-numeric / should never be model inputs
_EXCLUDE_COLS = {
    "source",          # string label (pvgis / zenodo)
    "generation_real_kwh",  # only in plant data, not pretrain
    "installed_capacity_kw",  # plant static metadata, not dynamic feature
}
_FLAG_PREFIX = "flag_"   # flag_long_gap, flag_negative, flag_nighttime_nonzero

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _load_data(csv_path: Path) -> pd.DataFrame:
    """Load pretrain_features.csv, parse IST index, return sorted DataFrame."""
    print(f"[data] Loading {csv_path} ...")
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if df.index.tz is None:
        import pytz
        df.index = df.index.tz_localize(pytz.timezone("Asia/Kolkata"),
                                         ambiguous="NaT", nonexistent="NaT")
    df = df.sort_index()
    print(f"  Rows: {len(df):,}  |  Cols: {len(df.columns)}  |  "
          f"Range: {df.index.min()} -> {df.index.max()}")
    return df


_CANONICAL_FEATURE_ORDER = [
    "irradiance",
    "ambient_temp",
    "module_temp",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "gen_lag_1d",
    "gen_lag_7d",
    "gen_roll7d",
]


def _select_feature_cols(df: pd.DataFrame, target: str) -> list[str]:
    """
    Return ordered list of numeric feature columns, prioritizing canonical features.
    """
    canonical_present = [c for c in _CANONICAL_FEATURE_ORDER if c in df.columns]
    if len(canonical_present) >= 4:
        return canonical_present

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [
        c for c in numeric_cols
        if c != target
        and c not in _EXCLUDE_COLS
        and not c.startswith(_FLAG_PREFIX)
    ]
    return feature_cols


def _impute_nans(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Forward-fill then median-fill sparse interior NaNs in feature columns."""
    df = df.copy()
    audit: dict[str, int] = {}
    for col in feature_cols + [TARGET_COL]:
        if col not in df.columns:
            continue
        n_before = int(df[col].isna().sum())
        if n_before == 0:
            continue
        df[col] = df[col].ffill()
        remaining = int(df[col].isna().sum())
        if remaining > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
        total_filled = n_before
        audit[col] = total_filled

    if audit:
        print("[data] NaN imputation audit (ffill -> median):")
        for col, n in audit.items():
            print(f"  {col:<30} {n} values imputed")
    else:
        print("[data] No NaNs found - no imputation needed.")
    return df


def _time_split(
    df: pd.DataFrame,
    val_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/val split - never shuffle temporal data."""
    n = len(df)
    split_idx = int(n * (1 - val_frac))
    train = df.iloc[:split_idx].copy()
    val   = df.iloc[split_idx:].copy()
    print(f"[split] Train: {len(train):,} rows ({train.index.min()} -> {train.index.max()})")
    print(f"[split] Val  : {len(val):,} rows ({val.index.min()} -> {val.index.max()})")
    return train, val


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    return {"rmse": rmse, "mae": mae}


# ===========================================================================
# 1. LSTM
# ===========================================================================

class SolarSequenceDataset:
    """
    Sliding-window dataset for the LSTM.

    Each sample is (X, y) where:
      X : shape (seq_len, n_features)  - past seq_len hours of features
      y : scalar                        - next-hour generation_norm
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        seq_len: int,
    ) -> None:
        import torch
        arr = df[feature_cols + [target_col]].values.astype(np.float32)
        self.X_all = torch.from_numpy(arr[:, :-1])   # (T, n_features)
        self.y_all = torch.from_numpy(arr[:, -1])    # (T,)
        self.seq_len = seq_len
        self.n_samples = len(arr) - seq_len

    def __len__(self) -> int:
        return max(self.n_samples, 0)

    def __getitem__(self, idx: int):
        x = self.X_all[idx : idx + self.seq_len]           # (seq_len, n_features)
        y = self.y_all[idx + self.seq_len]                  # scalar
        return x, y


class PretrainLSTM(object):
    """Stacked 2-layer LSTM for solar generation forecasting."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        import torch
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                # Layer norms on input (handles heterogeneous multi-source scale)
                self.input_norm = nn.LayerNorm(n_features)
                # Stacked LSTM: dropout is applied BETWEEN layers (not after last)
                self.lstm = nn.LSTM(
                    input_size=n_features,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                # Extra dropout before the head (regularises the final representation)
                self.head_drop = nn.Dropout(p=dropout)
                self.fc = nn.Linear(hidden_size, 1)

            def forward(self, x):           # x: (B, seq_len, n_features)
                x = self.input_norm(x)
                out, _ = self.lstm(x)       # out: (B, seq_len, hidden)
                last = out[:, -1, :]        # take last timestep
                last = self.head_drop(last)
                return self.fc(last).squeeze(-1)  # (B,)

        self._NetCls = _Net
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout


def train_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    model_path: Path,
    seq_len: int = 24,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """
    Train the stacked LSTM and save checkpoint.

    Returns dict with training history and final val metrics.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[LSTM] Device: {device}")
    print(f"[LSTM] Hyperparams: seq_len={seq_len}, hidden={hidden_size}, "
          f"layers={num_layers}, dropout={dropout}, epochs={epochs}, "
          f"batch={batch_size}, lr={lr}")

    # -- Datasets & Loaders ---------------------------------------------------
    n_features = len(feature_cols)
    train_ds = SolarSequenceDataset(train_df, feature_cols, TARGET_COL, seq_len)
    val_ds   = SolarSequenceDataset(val_df,   feature_cols, TARGET_COL, seq_len)

    print(f"[LSTM] Train sequences: {len(train_ds):,}  |  Val sequences: {len(val_ds):,}")
    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty - check seq_len vs dataset length.")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False,   # keep temporal order
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )

    # -- Model ----------------------------------------------------------------
    wrapper = PretrainLSTM(n_features, hidden_size, num_layers, dropout)
    model = wrapper._NetCls().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[LSTM] Trainable parameters: {n_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Cosine annealing: smoothly decay LR over the full training run
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 20
    )

    # -- Training loop --------------------------------------------------------
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    best_state: dict | None = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        train_losses: list[float] = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            # Gradient clipping prevents exploding gradients in LSTM
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # --- Validate ---
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                pred = model(x_batch)
                val_losses.append(criterion(pred, y_batch).item())

        train_loss = float(np.mean(train_losses))
        val_loss   = float(np.mean(val_losses))
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        # Track best checkpoint (by val loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Log every 5 epochs (and first/last)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"  Epoch [{epoch:>3}/{epochs}]  "
                f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  "
                f"lr={current_lr:.2e}  elapsed={elapsed:.1f}s"
            )

    # -- Final validation metrics (using best weights) ------------------------
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            pred = model(x_batch).cpu().numpy()
            all_preds.append(pred)
            all_true.append(y_batch.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_true)
    val_metrics = _metrics(y_true, y_pred)

    print(f"\n[LSTM] Best val_loss (MSE): {best_val_loss:.6f}")
    print(f"[LSTM] Val RMSE  : {val_metrics['rmse']:.6f}")
    print(f"[LSTM] Val MAE   : {val_metrics['mae']:.6f}")

    # -- Save checkpoint ------------------------------------------------------
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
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
        "val_metrics": val_metrics,
        "best_val_loss": best_val_loss,
        "epochs_trained": epochs,
    }
    torch.save(checkpoint, model_path)
    print(f"[LSTM] Checkpoint saved -> {model_path}")

    return {"history": history, "val_metrics": val_metrics}


# ===========================================================================
# 2. XGBoost
# ===========================================================================

def train_xgboost(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    model_path: Path,
    seed: int = 42,
    n_estimators: int = 500,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    early_stopping_rounds: int = 30,
) -> dict:
    """
    Train XGBoost regressor on tabular features (no sequences).

    Uses the same 80/20 temporal split as the LSTM.
    Early stopping is applied against val RMSE.

    Returns dict with val metrics.
    """
    try:
        import xgboost as xgb
    except ImportError:
        print("[XGBoost] xgboost not installed - skipping.")
        return {}

    set_seed(seed)

    print(f"\n[XGBoost] Hyperparams: n_estimators={n_estimators}, "
          f"max_depth={max_depth}, lr={learning_rate}, "
          f"subsample={subsample}, colsample_bytree={colsample_bytree}, "
          f"early_stopping={early_stopping_rounds}")

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df[TARGET_COL].values.astype(np.float32)
    X_val   = val_df[feature_cols].values.astype(np.float32)
    y_val   = val_df[TARGET_COL].values.astype(np.float32)

    print(f"[XGBoost] Train: {X_train.shape}  |  Val: {X_val.shape}")

    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        n_jobs=-1,
        verbosity=1,
    )

    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,    # print every 50 rounds
    )
    elapsed = time.time() - t0

    best_round = model.best_iteration
    y_pred = model.predict(X_val)
    val_metrics = _metrics(y_val, y_pred)

    print(f"\n[XGBoost] Training complete in {elapsed:.1f}s")
    print(f"[XGBoost] Best round : {best_round}")
    print(f"[XGBoost] Val RMSE   : {val_metrics['rmse']:.6f}")
    print(f"[XGBoost] Val MAE    : {val_metrics['mae']:.6f}")

    # Feature importances (top 15)
    importances = dict(zip(feature_cols, model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
    print("\n[XGBoost] Top feature importances:")
    for feat, imp in top_features:
        bar = "|" * int(imp * 40)
        print(f"  {feat:<30} {imp:.4f}  {bar}")

    # Save as JSON (portable, version-agnostic)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    # Save a companion metadata JSON alongside the model
    meta_path = model_path.with_suffix(".meta.json")
    meta = {
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
        "val_metrics": val_metrics,
        "best_round": int(best_round),
        "hyperparams": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "early_stopping_rounds": early_stopping_rounds,
        },
        "top_features": [{"feature": f, "importance": float(i)} for f, i in top_features],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[XGBoost] Model saved -> {model_path}")
    print(f"[XGBoost] Metadata   -> {meta_path}")

    return {"val_metrics": val_metrics, "best_round": int(best_round)}


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    # Ensure stdout can handle any characters on Windows cp1252 terminals
    import io
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    args = _parse_args()

    print("=" * 65)
    print("  SolarSense - Pretrain")
    print("=" * 65)

    # -- Load & prepare data --------------------------------------------------
    data_path = Path(args.data)
    if not data_path.exists():
        print(
            f"\nERROR: {data_path} not found.\n"
            "Run the preprocessing pipeline first:\n"
            "  python src/preprocessing/fetch_pvgis.py\n"
            "  python src/preprocessing/load_zenodo_data.py --rated-capacity <kW>\n"
            "  python src/preprocessing/align_sources.py --plant-capacity <kW> --pvgis-capacity <kWp>\n"
            "  python src/preprocessing/features.py\n"
        )
        sys.exit(1)

    set_seed(args.seed)

    df = _load_data(data_path)

    feature_cols = _select_feature_cols(df, TARGET_COL)
    print(f"\n[data] Feature columns ({len(feature_cols)}):")
    for fc in feature_cols:
        print(f"  {fc}")

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found in {data_path}. "
            f"Columns: {list(df.columns)}"
        )

    # Impute interior NaNs (ffill -> median)
    print()
    df = _impute_nans(df, feature_cols)

    # Drop any remaining rows with NaN in target or features
    n_before = len(df)
    df = df.dropna(subset=feature_cols + [TARGET_COL])
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"[data] Dropped {n_dropped} rows with unresolvable NaNs.")

    if len(df) == 0:
        raise ValueError("DataFrame is empty after NaN removal - check input data.")

    # Time-ordered split
    print()
    train_df, val_df = _time_split(df, val_frac=args.val_frac)

    # -- Results accumulator --------------------------------------------------
    results: dict[str, dict] = {}

    # -- LSTM -----------------------------------------------------------------
    if not args.skip_lstm:
        try:
            import torch  # noqa: F401
        except ImportError:
            print("[LSTM] torch not installed - skipping LSTM training.")
            args.skip_lstm = True

    if not args.skip_lstm:
        print("\n" + "-" * 65)
        print("  Training LSTM")
        print("-" * 65)
        lstm_results = train_lstm(
            train_df=train_df,
            val_df=val_df,
            feature_cols=feature_cols,
            model_path=Path(args.model_dir) / "pretrained_lstm.pt",
            seq_len=args.seq_len,
            hidden_size=args.hidden,
            num_layers=2,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        results["lstm"] = lstm_results

    # -- XGBoost --------------------------------------------------------------
    if not args.skip_xgb:
        print("\n" + "-" * 65)
        print("  Training XGBoost")
        print("-" * 65)
        xgb_results = train_xgboost(
            train_df=train_df,
            val_df=val_df,
            feature_cols=feature_cols,
            model_path=Path(args.model_dir) / "pretrained_xgb.json",
            seed=args.seed,
            n_estimators=args.xgb_n_estimators,
            max_depth=args.xgb_max_depth,
            learning_rate=args.xgb_lr,
            subsample=args.xgb_subsample,
            colsample_bytree=args.xgb_colsample,
            early_stopping_rounds=args.xgb_early_stop,
        )
        results["xgboost"] = xgb_results

    # -- Final summary ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("  PRETRAIN SUMMARY")
    print("=" * 65)
    if "lstm" in results:
        m = results["lstm"]["val_metrics"]
        print(f"  LSTM     - Val RMSE: {m['rmse']:.6f}   Val MAE: {m['mae']:.6f}")
    if "xgboost" in results:
        m = results["xgboost"]["val_metrics"]
        print(f"  XGBoost  - Val RMSE: {m['rmse']:.6f}   Val MAE: {m['mae']:.6f}")
    print()

    # Save combined results JSON
    results_path = Path(args.model_dir) / "pretrain_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip non-serialisable history arrays for the top-level summary
    serialisable: dict = {}
    if "lstm" in results:
        serialisable["lstm"] = {"val_metrics": results["lstm"]["val_metrics"]}
    if "xgboost" in results:
        serialisable["xgboost"] = results["xgboost"]
    with open(results_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"  Results summary -> {results_path}")
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pretrain LSTM and XGBoost on combined PVGIS + Zenodo data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--data",       default="data/processed/pretrain_features.csv",
                   help="Path to pretrain_features.csv")
    p.add_argument("--model-dir",  default="models",
                   help="Directory to save trained models")
    p.add_argument("--val-frac",   type=float, default=0.2,
                   help="Fraction of data to use as validation (time-ordered)")
    p.add_argument("--seed",       type=int,   default=42)

    # Architecture selection
    p.add_argument("--skip-lstm",  action="store_true",
                   help="Skip LSTM training")
    p.add_argument("--skip-xgb",   action="store_true",
                   help="Skip XGBoost training")

    # LSTM hyperparams
    lstm = p.add_argument_group("LSTM hyperparameters")
    lstm.add_argument("--seq-len",    type=int,   default=24,
                      help="Sliding window length (hours) for LSTM sequences")
    lstm.add_argument("--hidden",     type=int,   default=128,
                      help="LSTM hidden state size")
    lstm.add_argument("--dropout",    type=float, default=0.3,
                      help="Dropout probability between LSTM layers and before head")
    lstm.add_argument("--epochs",     type=int,   default=50)
    lstm.add_argument("--batch-size", type=int,   default=64)
    lstm.add_argument("--lr",         type=float, default=1e-3,
                      help="Adam learning rate")

    # XGBoost hyperparams
    xgb_g = p.add_argument_group("XGBoost hyperparameters")
    xgb_g.add_argument("--xgb-n-estimators", type=int,   default=500)
    xgb_g.add_argument("--xgb-max-depth",    type=int,   default=6)
    xgb_g.add_argument("--xgb-lr",           type=float, default=0.05)
    xgb_g.add_argument("--xgb-subsample",    type=float, default=0.8)
    xgb_g.add_argument("--xgb-colsample",    type=float, default=0.8)
    xgb_g.add_argument("--xgb-early-stop",   type=int,   default=30,
                        help="XGBoost early stopping rounds")

    return p.parse_args()


if __name__ == "__main__":
    main()
