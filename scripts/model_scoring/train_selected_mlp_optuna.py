#!/usr/bin/env python3
"""Train an Optuna-tuned MLP on selected ESM-C GFP embeddings."""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


TARGET_COL = "brightness_delta_to_source_wt"
NUMERIC_COLS = ["source_mut_count", "sfGFP_mut_count"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-dir", type=Path, default=Path("dataset/embedding/selected"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/selected_mlp"))
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-sizes", default="512,1024,2048")
    parser.add_argument("--high-quantile", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--study-name", default="selected_mlp")
    parser.add_argument("--storage", default=None)
    parser.add_argument("--optimize-metric", default="val_spearman", choices=["val_spearman", "val_r2", "val_top5_enrichment"])
    parser.add_argument("--include-seq-len", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--skip-final-refit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_stratify_labels(meta: pd.DataFrame, min_count: int = 20) -> np.ndarray:
    mut = meta["source_mut_count"].clip(upper=10)
    labels = meta["source_gfp"].astype(str) + "_m" + mut.astype(int).astype(str)
    counts = labels.value_counts()
    rare = labels.map(counts).lt(min_count)
    labels.loc[rare] = meta.loc[rare, "source_gfp"].astype(str) + "_other"

    counts = labels.value_counts()
    rare = labels.map(counts).lt(min_count)
    labels.loc[rare] = "all_other"
    return labels.to_numpy()


@dataclass
class PreparedData:
    x: np.ndarray
    y_scaled: np.ndarray
    y_raw: np.ndarray
    high_label: np.ndarray
    meta: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    y_scaler: StandardScaler
    extra_scaler: StandardScaler
    feature_info: dict
    high_threshold: float


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, high: np.ndarray, indices: np.ndarray):
        self.x = x
        self.y = y
        self.high = high
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        idx = self.indices[item]
        return (
            torch.from_numpy(self.x[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.high[idx], dtype=torch.float32),
        )


class BrightnessMLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int, hidden2: int, dropout1: float, dropout2: float):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(dropout2),
        )
        self.reg_head = nn.Linear(hidden2, 1)
        self.cls_head = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)
        return self.reg_head(z).squeeze(-1), self.cls_head(z).squeeze(-1)


def load_data(args: argparse.Namespace) -> PreparedData:
    emb_path = args.embedding_dir / "embeddings_mean.npy"
    meta_path = args.embedding_dir / "metadata.csv"
    if not emb_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing embeddings or metadata under {args.embedding_dir}")

    embeddings = np.load(emb_path).astype(np.float32, copy=False)
    meta = pd.read_csv(meta_path)
    if len(meta) != embeddings.shape[0]:
        raise ValueError(f"metadata rows ({len(meta)}) != embedding rows ({embeddings.shape[0]})")
    if args.target_col not in meta.columns:
        raise ValueError(f"Missing target column: {args.target_col}")

    indices = np.arange(len(meta))
    stratify = make_stratify_labels(meta)
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=args.seed,
        stratify=stratify,
    )
    temp_stratify = stratify[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=args.seed,
        stratify=temp_stratify,
    )

    numeric_cols = list(NUMERIC_COLS)
    if args.include_seq_len:
        numeric_cols.append("seq_len")
    source_cols = sorted(meta["source_gfp"].dropna().unique().tolist())

    numeric = meta[numeric_cols].astype(np.float32).to_numpy()
    extra_scaler = StandardScaler()
    numeric_scaled = numeric.copy()
    numeric_scaled[train_idx] = extra_scaler.fit_transform(numeric[train_idx])
    numeric_scaled[val_idx] = extra_scaler.transform(numeric[val_idx])
    numeric_scaled[test_idx] = extra_scaler.transform(numeric[test_idx])

    source_one_hot = np.zeros((len(meta), len(source_cols)), dtype=np.float32)
    source_to_i = {source: i for i, source in enumerate(source_cols)}
    for row_i, source in enumerate(meta["source_gfp"].astype(str)):
        source_one_hot[row_i, source_to_i[source]] = 1.0

    x = np.concatenate([embeddings, numeric_scaled.astype(np.float32), source_one_hot], axis=1)
    y_raw = meta[args.target_col].astype(np.float32).to_numpy()
    y_scaler = StandardScaler()
    y_scaled = y_raw.copy().reshape(-1, 1)
    y_scaled[train_idx] = y_scaler.fit_transform(y_scaled[train_idx])
    y_scaled[val_idx] = y_scaler.transform(y_scaled[val_idx])
    y_scaled[test_idx] = y_scaler.transform(y_scaled[test_idx])
    y_scaled = y_scaled.reshape(-1).astype(np.float32)

    high_threshold = float(np.quantile(y_raw[train_idx], args.high_quantile))
    high_label = (y_raw >= high_threshold).astype(np.float32)

    feature_info = {
        "embedding_dim": int(embeddings.shape[1]),
        "numeric_cols": numeric_cols,
        "source_cols": source_cols,
        "input_dim": int(x.shape[1]),
    }

    return PreparedData(
        x=x.astype(np.float32, copy=False),
        y_scaled=y_scaled,
        y_raw=y_raw,
        high_label=high_label,
        meta=meta,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        y_scaler=y_scaler,
        extra_scaler=extra_scaler,
        feature_info=feature_info,
        high_threshold=high_threshold,
    )


def make_loader(data: PreparedData, indices: np.ndarray, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = ArrayDataset(data.x, data.y_scaled, data.high_label, indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def concat_indices(*arrays: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(x, dtype=np.int64) for x in arrays])


def make_train_val_refit_data(data: PreparedData, high_quantile: float) -> PreparedData:
    train_val_idx = concat_indices(data.train_idx, data.val_idx)
    embedding_dim = int(data.feature_info["embedding_dim"])
    numeric_cols = list(data.feature_info["numeric_cols"])
    numeric_start = embedding_dim
    numeric_end = embedding_dim + len(numeric_cols)

    x = data.x.copy()
    numeric = data.meta[numeric_cols].astype(np.float32).to_numpy()
    extra_scaler = StandardScaler()
    x[train_val_idx, numeric_start:numeric_end] = extra_scaler.fit_transform(numeric[train_val_idx])
    x[data.test_idx, numeric_start:numeric_end] = extra_scaler.transform(numeric[data.test_idx])

    y_scaler = StandardScaler()
    y_scaled = data.y_raw.reshape(-1, 1).astype(np.float32)
    y_scaled[train_val_idx] = y_scaler.fit_transform(y_scaled[train_val_idx])
    y_scaled[data.test_idx] = y_scaler.transform(y_scaled[data.test_idx])
    y_scaled = y_scaled.reshape(-1).astype(np.float32)

    high_threshold = float(np.quantile(data.y_raw[train_val_idx], high_quantile))
    high_label = (data.y_raw >= high_threshold).astype(np.float32)

    return replace(
        data,
        x=x.astype(np.float32, copy=False),
        y_scaled=y_scaled,
        high_label=high_label,
        y_scaler=y_scaler,
        extra_scaler=extra_scaler,
        high_threshold=high_threshold,
    )


def parse_batch_sizes(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("--batch-sizes must contain at least one integer.")
    return values


def suggest_params(trial: optuna.Trial, batch_sizes: list[int]) -> dict:
    return {
        "hidden1": trial.suggest_categorical("hidden1", [384, 512, 768, 1024]),
        "hidden2": trial.suggest_categorical("hidden2", [128, 256, 384, 512]),
        "dropout1": trial.suggest_float("dropout1", 0.05, 0.40),
        "dropout2": trial.suggest_float("dropout2", 0.00, 0.30),
        "lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", batch_sizes),
        "alpha": trial.suggest_float("alpha", 0.10, 0.80),
        "huber_beta": trial.suggest_categorical("huber_beta", [0.3, 0.5, 1.0]),
    }


def inverse_y(y_scaled: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(y_scaled.reshape(-1, 1)).reshape(-1)


def top_enrichment(y_high: np.ndarray, score: np.ndarray, frac: float) -> float:
    baseline = float(y_high.mean())
    if baseline <= 0:
        return float("nan")
    n_top = max(1, int(round(len(score) * frac)))
    top_idx = np.argsort(score)[-n_top:]
    return float(y_high[top_idx].mean() / baseline)


def metric_dict(prefix: str, y_true: np.ndarray, y_pred: np.ndarray, high: np.ndarray, logits: np.ndarray) -> dict:
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    mse = mean_squared_error(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred).statistic
    if not np.isfinite(spearman):
        spearman = 0.0
    out = {
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mse)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
        f"{prefix}_spearman": float(spearman),
        f"{prefix}_top1_enrichment": top_enrichment(high, y_pred, 0.01),
        f"{prefix}_top5_enrichment": top_enrichment(high, y_pred, 0.05),
        f"{prefix}_top1_true_mean": float(y_true[np.argsort(y_pred)[-max(1, int(round(len(y_pred) * 0.01))):]].mean()),
        f"{prefix}_top5_true_mean": float(y_true[np.argsort(y_pred)[-max(1, int(round(len(y_pred) * 0.05))):]].mean()),
    }
    if len(np.unique(high)) == 2:
        out[f"{prefix}_auroc"] = float(roc_auc_score(high, prob))
        out[f"{prefix}_auprc"] = float(average_precision_score(high, prob))
    else:
        out[f"{prefix}_auroc"] = float("nan")
        out[f"{prefix}_auprc"] = float("nan")
    return out


def evaluate(model: nn.Module, loader: DataLoader, data: PreparedData, device: torch.device, prefix: str) -> dict:
    model.eval()
    pred_scaled, logits, y_scaled, high = [], [], [], []
    with torch.no_grad():
        for xb, yb, hb in loader:
            xb = xb.to(device)
            reg, cls = model(xb)
            pred_scaled.append(reg.cpu().numpy())
            logits.append(cls.cpu().numpy())
            y_scaled.append(yb.numpy())
            high.append(hb.numpy())
    pred_scaled_np = np.concatenate(pred_scaled)
    y_scaled_np = np.concatenate(y_scaled)
    logits_np = np.concatenate(logits)
    high_np = np.concatenate(high)
    y_true = inverse_y(y_scaled_np, data.y_scaler)
    y_pred = inverse_y(pred_scaled_np, data.y_scaler)
    return metric_dict(prefix, y_true, y_pred, high_np, logits_np)


def train_one(
    params: dict,
    data: PreparedData,
    args: argparse.Namespace,
    device: torch.device,
    trial: optuna.Trial | None = None,
) -> tuple[dict, dict]:
    set_seed(args.seed if trial is None else args.seed + trial.number)
    batch_size = int(params["batch_size"])
    train_loader = make_loader(data, data.train_idx, batch_size, True, args.num_workers)
    val_loader = make_loader(data, data.val_idx, batch_size, False, args.num_workers)

    model = BrightnessMLP(
        input_dim=data.feature_info["input_dim"],
        hidden1=int(params["hidden1"]),
        hidden2=int(params["hidden2"]),
        dropout1=float(params["dropout1"]),
        dropout2=float(params["dropout2"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    reg_loss_fn = nn.SmoothL1Loss(beta=float(params["huber_beta"]))
    pos = float(data.high_label[data.train_idx].sum())
    neg = float(len(data.train_idx) - pos)
    if pos <= 0:
        raise ValueError("No positive high-bright labels in the training split.")
    cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))

    best_score = -float("inf")
    best_metrics = {}
    best_state = None
    bad_epochs = 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb, hb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            hb = hb.to(device, non_blocking=True)
            reg, cls = model(xb)
            loss = reg_loss_fn(reg, yb) + float(params["alpha"]) * cls_loss_fn(cls, hb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = evaluate(model, val_loader, data, device, "val")
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(np.mean(train_losses))
        score = float(metrics[args.optimize_metric])
        if not np.isfinite(score):
            score = -1e12
        if trial is not None:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if score > best_score:
            best_score = score
            best_metrics = metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training finished without a best state.")
    return best_metrics, best_state


def train_fixed_epochs(
    params: dict,
    data: PreparedData,
    args: argparse.Namespace,
    device: torch.device,
    train_idx: np.ndarray,
    epochs: int,
) -> dict:
    set_seed(args.seed)
    batch_size = int(params["batch_size"])
    train_loader = make_loader(data, train_idx, batch_size, True, args.num_workers)
    model = BrightnessMLP(
        input_dim=data.feature_info["input_dim"],
        hidden1=int(params["hidden1"]),
        hidden2=int(params["hidden2"]),
        dropout1=float(params["dropout1"]),
        dropout2=float(params["dropout2"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    reg_loss_fn = nn.SmoothL1Loss(beta=float(params["huber_beta"]))
    pos = float(data.high_label[train_idx].sum())
    neg = float(len(train_idx) - pos)
    if pos <= 0:
        raise ValueError("No positive high-bright labels in the final training split.")
    cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb, hb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            hb = hb.to(device, non_blocking=True)
            reg, cls = model(xb)
            loss = reg_loss_fn(reg, yb) + float(params["alpha"]) * cls_loss_fn(cls, hb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        logging.info("final_refit_epoch=%d/%d train_loss=%.6f", epoch, epochs, float(np.mean(train_losses)))

    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_final_refit_outputs(
    best_params: dict,
    final_state: dict,
    final_data: PreparedData,
    args: argparse.Namespace,
    device: torch.device,
    final_epochs: int,
) -> None:
    test_loader = make_loader(final_data, final_data.test_idx, int(best_params["batch_size"]), False, args.num_workers)
    model = BrightnessMLP(
        input_dim=final_data.feature_info["input_dim"],
        hidden1=int(best_params["hidden1"]),
        hidden2=int(best_params["hidden2"]),
        dropout1=float(best_params["dropout1"]),
        dropout2=float(best_params["dropout2"]),
    ).to(device)
    model.load_state_dict(final_state)
    final_metrics = evaluate(model, test_loader, final_data, device, "test")
    torch.save(
        {
            "model_state_dict": final_state,
            "best_params": best_params,
            "feature_info": final_data.feature_info,
            "target_col": args.target_col,
            "high_quantile": args.high_quantile,
            "high_threshold": final_data.high_threshold,
            "final_epochs": final_epochs,
            "refit": "train_plus_val_fixed_epochs",
        },
        args.output_dir / "final_model.pt",
    )
    joblib.dump(
        {"y_scaler": final_data.y_scaler, "extra_scaler": final_data.extra_scaler},
        args.output_dir / "final_scalers.joblib",
    )
    (args.output_dir / "final_metrics.json").write_text(json.dumps(final_metrics, indent=2, sort_keys=True) + "\n")
    pred_rows = predict_rows(model, test_loader, final_data, final_data.test_idx, device)
    pred_rows.to_csv(args.output_dir / "final_test_predictions.csv", index=False)
    logging.info("final_refit_saved output_dir=%s final_epochs=%d", args.output_dir, final_epochs)
    logging.info("final_refit_test_metrics=%s", json.dumps(final_metrics, sort_keys=True))


def save_outputs(best_params: dict, best_state: dict, data: PreparedData, args: argparse.Namespace, device: torch.device) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_loader = make_loader(data, data.test_idx, int(best_params["batch_size"]), False, args.num_workers)
    val_loader = make_loader(data, data.val_idx, int(best_params["batch_size"]), False, args.num_workers)
    model = BrightnessMLP(
        input_dim=data.feature_info["input_dim"],
        hidden1=int(best_params["hidden1"]),
        hidden2=int(best_params["hidden2"]),
        dropout1=float(best_params["dropout1"]),
        dropout2=float(best_params["dropout2"]),
    ).to(device)
    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, data, device, "val")
    test_metrics = evaluate(model, test_loader, data, device, "test")
    metrics = {**val_metrics, **test_metrics}

    torch.save(
        {
            "model_state_dict": best_state,
            "best_params": best_params,
            "feature_info": data.feature_info,
            "target_col": args.target_col,
            "high_quantile": args.high_quantile,
            "high_threshold": data.high_threshold,
        },
        args.output_dir / "best_model.pt",
    )
    joblib.dump({"y_scaler": data.y_scaler, "extra_scaler": data.extra_scaler}, args.output_dir / "scalers.joblib")
    np.savez(args.output_dir / "split_indices.npz", train=data.train_idx, val=data.val_idx, test=data.test_idx)
    (args.output_dir / "best_params.json").write_text(json.dumps(best_params, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    pred_rows = predict_rows(model, test_loader, data, data.test_idx, device)
    pred_rows.to_csv(args.output_dir / "test_predictions.csv", index=False)
    logging.info("saved_outputs=%s", args.output_dir)
    logging.info("test_metrics=%s", json.dumps(test_metrics, sort_keys=True))


def predict_rows(model: nn.Module, loader: DataLoader, data: PreparedData, indices: np.ndarray, device: torch.device) -> pd.DataFrame:
    model.eval()
    pred_scaled, logits = [], []
    with torch.no_grad():
        for xb, _, _ in loader:
            reg, cls = model(xb.to(device))
            pred_scaled.append(reg.cpu().numpy())
            logits.append(cls.cpu().numpy())
    y_pred = inverse_y(np.concatenate(pred_scaled), data.y_scaler)
    prob = 1.0 / (1.0 + np.exp(-np.concatenate(logits)))
    cols = ["record_id", "source_gfp", "source_mut_count", "sfGFP_mut_count"]
    out = data.meta.iloc[indices][cols].copy()
    out["y_true"] = data.y_raw[indices]
    out["y_pred"] = y_pred
    out["high_label"] = data.high_label[indices].astype(int)
    out["high_prob"] = prob
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    data = load_data(args)
    batch_sizes = parse_batch_sizes(args.batch_sizes)

    logging.info("device=%s", device)
    logging.info("rows train=%d val=%d test=%d", len(data.train_idx), len(data.val_idx), len(data.test_idx))
    logging.info("feature_info=%s", data.feature_info)
    logging.info("target=%s high_quantile=%.3f high_threshold=%.6f", args.target_col, args.high_quantile, data.high_threshold)
    logging.info("batch_sizes=%s", batch_sizes)
    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage = args.storage or f"sqlite:///{args.output_dir / 'optuna.db'}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, batch_sizes)
        logging.info("trial=%d started params=%s", trial.number, params)
        metrics, _ = train_one(params, data, args, device, trial)
        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        logging.info("trial=%d finished %s=%.6f metrics=%s", trial.number, args.optimize_metric, metrics[args.optimize_metric], metrics)
        return float(metrics[args.optimize_metric])

    study.optimize(objective, n_trials=args.n_trials, n_jobs=1, gc_after_trial=True)
    study.trials_dataframe().to_csv(args.output_dir / "optuna_trials.csv", index=False)

    best_params = dict(study.best_trial.params)
    logging.info("best_trial=%d best_value=%.6f", study.best_trial.number, study.best_value)
    logging.info("best_params=%s", best_params)
    best_metrics, best_state = train_one(best_params, data, args, device, None)
    save_outputs(best_params, best_state, data, args, device)
    if not args.skip_final_refit:
        final_epochs = int(best_metrics.get("epoch", args.max_epochs))
        final_data = make_train_val_refit_data(data, args.high_quantile)
        final_train_idx = concat_indices(final_data.train_idx, final_data.val_idx)
        logging.info("final_refit_started train_plus_val_rows=%d test_rows=%d final_epochs=%d", len(final_train_idx), len(final_data.test_idx), final_epochs)
        final_state = train_fixed_epochs(best_params, final_data, args, device, final_train_idx, final_epochs)
        save_final_refit_outputs(best_params, final_state, final_data, args, device, final_epochs)


if __name__ == "__main__":
    main()
