import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.base import BaseEstimator, RegressorMixin
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class SoilCNN(nn.Module):
    def __init__(
        self,
        input_length: int,
        start_filters: int = 32,
        dropout: float = 0.2,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, start_filters, kernel_size=kernel_size, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
            nn.Conv1d(
                start_filters, start_filters * 2, kernel_size=kernel_size, padding=0
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
            nn.Conv1d(
                start_filters * 2, start_filters * 4, kernel_size=kernel_size, padding=0
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
            nn.Conv1d(
                start_filters * 4, start_filters * 8, kernel_size=kernel_size, padding=0
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_length)  # [B, C, L]
            out = self.features(dummy)
            flattened_size = out.shape[1] * out.shape[2]

        self.fc = nn.Linear(flattened_size, 1)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        return x


class EarlyStopping:
    def __init__(
        self,
        patience: int = 60,
        mode: str = "min",
        delta: float = 0.0,
        verbose: bool = False,
    ):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.verbose = verbose
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_state = None

    def step(self, metric: float, model: nn.Module) -> bool:
        score = -metric if self.mode == "max" else metric
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(model)
            return False

        improvement = (
            (score < self.best_score - self.delta)
            if self.mode == "min"
            else (score > self.best_score + self.delta)
        )
        if improvement:
            self.best_score = score
            self._save_checkpoint(model)
            self.counter = 0
            if self.verbose:
                print("[EarlyStopping] Improvement detected. Reset counter to 0.")
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(
                    f"[EarlyStopping] No improvement. Counter: {self.counter}/{self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("[EarlyStopping] Patience reached. Stopping training.")
                return True
            return False

    def _save_checkpoint(self, model: nn.Module):
        self.best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class _ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        # Expect X as [N, L], y as [N] or [N, 1]
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D [N, L], got {X.shape}")
        self.X = X.astype(np.float32, copy=False)
        self.y = (
            None
            if y is None
            else np.asarray(y).reshape(-1, 1).astype(np.float32, copy=False)
        )

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i: int):
        x = self.X[i]  # [L]
        x = np.expand_dims(x, 0)  # [1, L] for Conv1d
        if self.y is None:
            return torch.from_numpy(x)
        return torch.from_numpy(x), torch.from_numpy(self.y[i])


def _train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    running = 0.0
    n_batches = 0
    for batch in loader:
        xb, yb = batch
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        running += float(loss.item())
        n_batches += 1
    return running / max(n_batches, 1)


@torch.no_grad()
def _evaluate(model, loader, criterion, device) -> float:
    model.eval()
    running = 0.0
    n_batches = 0
    for batch in loader:
        xb, yb = batch
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        preds = model(xb)
        loss = criterion(preds, yb)
        running += float(loss.item())
        n_batches += 1
    return running / max(n_batches, 1)


@torch.no_grad()
def _predict(model, X: np.ndarray, device, batch_size: int = 1024) -> np.ndarray:
    ds = _ArrayDataset(X, None)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    preds = []
    for xb in dl:
        xb = xb.to(device, non_blocking=True)
        out = model(xb).detach().cpu().numpy()  # [B, 1]
        preds.append(out)
    return np.vstack(preds)  # [N, 1]


class CNN1DRegressor(BaseEstimator, RegressorMixin):
    """
    Sklearn-compatible 1D CNN regressor with Ensemble support.

    Parameters (tunable):
      - ensemble_size: int (default 1) -> If >1, trains k models with different val splits.
      - start_filters: int (default 32)
      - dropout: float in [0,1] (default 0.2)
      - lr: float (default 1e-3)
      - weight_decay: float (default 0.0)
      - batch_size: int (default 300)
      - max_epochs: int (default 500)
      - patience: int early stop patience on val loss (default 60)
      - scheduler_patience: ReduceLROnPlateau patience (default 50)
      - val_fraction: float in (0,1) internal validation split (default 0.1)
      - random_state: int (default 42)
      - device: "auto" | "cpu" | "cuda" (default "auto")
      - num_workers: dataloader workers (default 0)
      - verbose: bool (default False)
    """

    def __init__(
        self,
        ensemble_size: int = 1,
        start_filters: int = 32,
        kernel_size: int = 5,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 300,
        max_epochs: int = 500,
        patience: int = 60,
        scheduler_patience: int = 50,
        val_fraction: float = 0.1,
        random_state: int = 42,
        device: str = "auto",
        num_workers: int = 0,
        verbose: bool = False,
    ):
        self.ensemble_size = int(ensemble_size)
        self.start_filters = int(start_filters)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.scheduler_patience = int(scheduler_patience)
        self.val_fraction = float(val_fraction)
        self.random_state = int(random_state)
        self.device = device
        self.num_workers = int(num_workers)
        self.verbose = bool(verbose)

        # Fitted attributes
        self.models_: List[nn.Module] = []  # List to store ensemble members
        self.device_: Optional[torch.device] = None
        self.input_length_: Optional[int] = None

    def _select_device(self) -> torch.device:
        if self.device == "cpu":
            return torch.device("cpu")
        if self.device == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        # auto
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(self, input_length: int) -> nn.Module:
        return SoilCNN(
            input_length=input_length,
            start_filters=self.start_filters,
            dropout=self.dropout,
            kernel_size=self.kernel_size,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Ensure numpy arrays and correct dtypes
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)

        if X.ndim != 2:
            raise ValueError(
                f"CNN1DRegressor expects 2D X [n_samples, n_features]. Got shape: {X.shape}"
            )

        self.input_length_ = int(X.shape[1])
        self.device_ = self._select_device()
        self.models_ = []  # Reset models

        y_proc = y.astype(np.float32, copy=False)
        n = X.shape[0]

        # Determine how many models to train
        n_estimators = max(1, self.ensemble_size)

        print(f"Training ensemble of {n_estimators} models...")

        for i in range(n_estimators):
            if self.verbose:
                print(f"\n--- Training Model {i+1}/{n_estimators} ---")

            # Use a different seed for each model to get different val splits and initialization
            current_seed = self.random_state + i
            model = self._fit_single(X, y_proc, n, current_seed)
            self.models_.append(model)

        return self

    def _fit_single(self, X, y, n, seed):
        """Helper to train one single model with a specific seed."""
        rng = np.random.RandomState(seed)

        # Internal train/val split for early stopping
        val_fraction = max(0.0, min(0.5, float(self.val_fraction)))
        n_val = int(round(n * val_fraction))
        n_val = max(1, min(n_val, n - 1)) if n > 2 and val_fraction > 0 else 0

        if n_val > 0:
            idx = rng.permutation(n)
            val_idx = idx[:n_val]
            tr_idx = idx[n_val:]
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
        else:
            X_tr, y_tr = X, y
            X_val, y_val = None, None

        # Datasets and loaders
        train_ds = _ArrayDataset(X_tr, y_tr)
        train_dl = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        if X_val is not None:
            val_ds = _ArrayDataset(X_val, y_val)
            val_dl = DataLoader(
                val_ds,
                batch_size=min(self.batch_size, 1024),
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )
        else:
            val_dl = None

        # Set manual seed for torch to ensure model init variance follows the rng seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = self._build_model(input_length=self.input_length_).to(self.device_)
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=self.scheduler_patience,
        )
        early = EarlyStopping(patience=self.patience, mode="min", verbose=self.verbose)

        # Loop
        iterator = range(1, self.max_epochs + 1)
        # if not self.verbose:
        #     # Only show tqdm if not verbose (to avoid clutter with print statements)
        #     iterator = tqdm(iterator, desc=f"Model (seed {seed})")

        for epoch in iterator:
            train_loss = _train_one_epoch(
                model, train_dl, optimizer, criterion, self.device_
            )
            val_loss = train_loss
            if val_dl is not None:
                val_loss = _evaluate(model, val_dl, criterion, self.device_)

            if self.verbose:
                print(
                    f"Epoch {epoch:03d}/{self.max_epochs} - loss: {train_loss:.6f} - val_loss: {val_loss:.6f}"
                )

            scheduler.step(val_loss)
            stop = early.step(val_loss, model)
            if stop:
                break

        # Restore best weights if available
        if early.best_state is not None:
            early.restore_best(model)

        return model

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.models_ or self.device_ is None:
            raise RuntimeError("Estimator not fitted. Call fit() before predict().")

        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                f"CNN1DRegressor expects 2D X [n_samples, n_features]. Got shape: {X.shape}"
            )

        # Accumulate predictions from all ensemble members
        ensemble_preds = []
        for model in self.models_:
            preds = _predict(
                model, X, self.device_, batch_size=min(self.batch_size, 1024)
            )  # [N, 1]
            ensemble_preds.append(preds)

        # Average the predictions
        avg_preds = np.mean(ensemble_preds, axis=0)  # [N, 1]

        return avg_preds.reshape(-1).astype(np.float32, copy=False)
