"""
src/utils/model.py
------------------
Reusable neural network architecture, dataset definition, and evaluation metrics
for SolarSense solar generation forecasting models.

Architecture:
    SolarLSTM: Stacked multi-layer LSTM with input LayerNorm, inter-layer dropout,
               head dropout, and linear projection head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pytz

TARGET_COL = "generation_norm"
FLAG_PREFIX = "flag_"
EXCLUDE_COLS = {
    "source",
    "generation_real_kwh",
    "installed_capacity_kw",
}


CANONICAL_FEATURE_ORDER = [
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


def load_solar_features(
    csv_path: Union[str, Path],
    target_col: str = TARGET_COL,
    requested_feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load a preprocessed feature CSV, localize/convert index to IST timezone,
    and extract numeric feature column names.

    Args:
        csv_path: Path to feature CSV.
        target_col: Target column name.
        requested_feature_cols: Optional list of explicit feature columns (e.g. from checkpoint).

    Returns:
        (df, feature_cols) tuple.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature file not found: {csv_path}")

    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    ist = pytz.timezone("Asia/Kolkata")
    if df.index.tz is None:
        df.index = df.index.tz_localize(ist, ambiguous="NaT", nonexistent="NaT")
    else:
        df.index = df.index.tz_convert(ist)

    df = df.sort_index()

    if requested_feature_cols is not None:
        # Use exact requested columns that exist in DataFrame
        feature_cols = [c for c in requested_feature_cols if c in df.columns]
    else:
        # Check canonical features first
        canonical_present = [c for c in CANONICAL_FEATURE_ORDER if c in df.columns]
        if len(canonical_present) >= 4:
            feature_cols = canonical_present
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [
                c for c in numeric_cols
                if c != target_col
                and c not in EXCLUDE_COLS
                and not c.startswith(FLAG_PREFIX)
            ]

    # Impute sparse interior NaNs using ffill then median
    for col in feature_cols + [target_col]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].ffill()
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=feature_cols + [target_col])
    return df, feature_cols


def chronological_split(
    df: pd.DataFrame,
    test_frac: float = 0.20,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split time-series data chronologically into train, val, and test partitions.
    Never shuffles temporal data.

    Layout:
      [--------- Train ---------][--- Val ---][----- Test (Held-out) -----]

    Args:
        df: Input DataFrame with time index.
        test_frac: Fraction of total data reserved for final held-out test (e.g. 0.20 ~ 2.4 months of 1 year).
        val_frac: Fraction of training portion reserved for validation / early stopping.

    Returns:
        (train_df, val_df, test_df)
    """
    n_total = len(df)
    test_size = int(n_total * test_frac)
    train_val_size = n_total - test_size

    val_size = int(train_val_size * val_frac)
    train_size = train_val_size - val_size

    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size:train_val_size].copy()
    test_df = df.iloc[train_val_size:].copy()

    return train_df, val_df, test_df


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persistence: Optional[np.ndarray] = None,
    daylight_threshold: float = 0.01,
) -> Dict[str, float]:
    """
    Compute RMSE, MAE, MAPE (daylight only), and Forecast-Skill score.

    Args:
        y_true: Array of ground-truth values (0-1 normalized or kWh).
        y_pred: Array of predicted values.
        y_persistence: Optional array of naive persistence predictions (same hour yesterday).
        daylight_threshold: Minimum actual value to include in MAPE calculation.

    Returns:
        Dictionary with computed metrics.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Ensure no negative predictions for physical solar generation
    y_pred_clipped = np.clip(y_pred, 0.0, None)

    rmse = float(np.sqrt(np.mean((y_true - y_pred_clipped) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred_clipped)))

    # MAPE on daylight values to avoid division by zero at night
    daylight_mask = y_true > daylight_threshold
    if np.any(daylight_mask):
        mape = float(np.mean(np.abs((y_true[daylight_mask] - y_pred_clipped[daylight_mask]) / y_true[daylight_mask])) * 100.0)
    else:
        mape = float("nan")

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
    }

    if y_persistence is not None:
        y_persistence = np.asarray(y_persistence, dtype=np.float64)
        rmse_naive = float(np.sqrt(np.mean((y_true - y_persistence) ** 2)))
        mae_naive = float(np.mean(np.abs(y_true - y_persistence)))
        skill_score = 1.0 - (rmse / rmse_naive) if rmse_naive > 0 else 0.0
        metrics["rmse_naive"] = rmse_naive
        metrics["mae_naive"] = mae_naive
        metrics["skill_score"] = float(skill_score)

    return metrics


# ---------------------------------------------------------------------------
# PyTorch Model & Dataset Definition
# ---------------------------------------------------------------------------

class SolarSequenceDataset:
    """
    Sliding-window sequence dataset for LSTM solar generation forecasting.

    Given a sequence of length seq_len (hours t-seq_len to t-1), predicts
    the target value at time t.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = TARGET_COL,
        seq_len: int = 24,
    ) -> None:
        import torch

        self.timestamps = df.index[seq_len:].tolist()
        arr = df[feature_cols + [target_col]].values.astype(np.float32)
        self.X_all = torch.from_numpy(arr[:, :-1])  # (T, n_features)
        self.y_all = torch.from_numpy(arr[:, -1])   # (T,)
        self.seq_len = seq_len
        self.n_samples = max(len(arr) - seq_len, 0)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        x = self.X_all[idx : idx + self.seq_len]  # (seq_len, n_features)
        y = self.y_all[idx + self.seq_len]         # scalar
        return x, y


def build_solar_lstm(
    n_features: int,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
):
    """Factory creating an instance of SolarLSTM nn.Module."""
    import torch
    import torch.nn as nn

    class SolarLSTM(nn.Module):
        """
        Stacked 2-layer LSTM with input LayerNorm, inter-layer dropout,
        dropout before projection head, and a Linear regression head.
        """

        def __init__(
            self,
            n_features: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.n_features = n_features
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.dropout = dropout

            # Input LayerNorm handles varying scale across sources
            self.input_norm = nn.LayerNorm(n_features)

            # Stacked LSTM with inter-layer dropout
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )

            # Regularizing dropout before final linear prediction head
            self.head_drop = nn.Dropout(p=dropout)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: Input tensor of shape (batch_size, seq_len, n_features)
            Returns:
                Predicted generation scalar per sample, shape (batch_size,)
            """
            x = self.input_norm(x)
            out, _ = self.lstm(x)              # (batch_size, seq_len, hidden_size)
            last_step = out[:, -1, :]          # (batch_size, hidden_size)
            last_step = self.head_drop(last_step)
            out_scalar = self.fc(last_step).squeeze(-1)  # (batch_size,)
            return out_scalar

        def freeze_early_layers(self, freeze: bool = True) -> Dict[str, int]:
            """
            Optionally freeze input norm and early LSTM layer(s).

            When freeze=True:
              - input_norm parameters -> frozen (requires_grad = False)
              - lstm layer 0 parameters (weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0) -> frozen
              - lstm layer 1 and fc head -> remain trainable

            Returns:
                dict with counts of frozen and trainable parameters.
            """
            for name, param in self.named_parameters():
                if freeze:
                    if "input_norm" in name or "_l0" in name:
                        param.requires_grad = False
                    else:
                        param.requires_grad = True
                else:
                    param.requires_grad = True

            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            frozen_params = sum(p.numel() for p in self.parameters() if not p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())

            return {
                "total_params": total_params,
                "trainable_params": trainable_params,
                "frozen_params": frozen_params,
            }

    return SolarLSTM(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
