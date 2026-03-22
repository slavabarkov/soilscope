from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import LimeSoDa
import numpy as np
import pandas as pd
import yaml
from rich.console import Console
from rich.table import Table
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor

from src.model.cnn1d_sklearn import CNN1DRegressor


OSSL_URLS = {
    "soillab_L1": "https://storage.googleapis.com/soilspec4gg-public/ossl_soillab_L1_v1.2.csv.gz",
    "mir_L0": "https://storage.googleapis.com/soilspec4gg-public/ossl_mir_L0_v1.2.csv.gz",
    "visnir_L0": "https://storage.googleapis.com/soilspec4gg-public/ossl_visnir_L0_v1.2.csv.gz",
}

JOIN_KEYS = ["dataset.code_ascii_txt", "id.layer_uuid_txt"]


def _spectral_url(spectral_type: str) -> str:
    st = spectral_type.lower()
    if st not in ("mir", "visnir"):
        raise ValueError("spectra_type must be 'mir' or 'visnir'")
    return OSSL_URLS["mir_L0"] if st == "mir" else OSSL_URLS["visnir_L0"]


def _spectral_prefix_and_regex(spectral_type: str) -> Tuple[str, re.Pattern]:
    if spectral_type.lower() == "mir":
        return "scan_mir.", re.compile(r"^scan_mir\.(\d+)_abs$")
    return "scan_visnir.", re.compile(r"^scan_visnir\.(\d+)_ref$")


def _resolve_source(
    path_or_url: str, cache_dir: Optional[Union[str, Path]] = None
) -> str:
    if cache_dir is None:
        return path_or_url

    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    fname = cache_dir / os.path.basename(path_or_url)
    if fname.exists():
        return str(fname)

    import requests

    with requests.get(path_or_url, stream=True) as r:
        r.raise_for_status()
        with open(fname, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return str(fname)


def load_soillab_l1(
    target_columns: List[str],
    cache_dir: Optional[Union[str, Path]] = None,
    dataset_codes: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    src = _resolve_source(OSSL_URLS["soillab_L1"], cache_dir)
    cols = list(JOIN_KEYS) + list(target_columns)
    usecols = set(cols)

    df = pd.read_csv(
        src,
        compression="gzip",
        low_memory=False,
        usecols=lambda c: c in usecols,
    )

    if dataset_codes is not None:
        dataset_codes = set(dataset_codes)
        df = df[df["dataset.code_ascii_txt"].isin(dataset_codes)].copy()

    if target_columns:
        df = df.dropna(subset=target_columns, how="all")

    df = df.drop_duplicates(subset=JOIN_KEYS)
    return df


def iter_spectral_chunks(
    spectral_type: str,
    cache_dir: Optional[Union[str, Path]] = None,
    chunk_size: int = 50_000,
    dataset_codes_filter: Optional[Iterable[str]] = None,
) -> Iterable[pd.DataFrame]:
    src = _resolve_source(_spectral_url(spectral_type), cache_dir)
    prefix, _ = _spectral_prefix_and_regex(spectral_type)

    def usecols_fn(col: str) -> bool:
        return (col in JOIN_KEYS) or col.startswith(prefix)

    reader = pd.read_csv(
        src,
        compression="gzip",
        low_memory=False,
        chunksize=int(chunk_size),
        usecols=usecols_fn,
    )

    if dataset_codes_filter is None:
        yield from reader
        return

    filt = set(dataset_codes_filter)
    for chunk in reader:
        chunk = chunk[chunk["dataset.code_ascii_txt"].isin(filt)]
        if not chunk.empty:
            yield chunk


def get_spectral_columns(df: pd.DataFrame, spectral_type: str) -> List[str]:
    prefix, regex = _spectral_prefix_and_regex(spectral_type)
    cols = [c for c in df.columns if c.startswith(prefix)]

    def key(c: str) -> int:
        m = regex.match(c)
        return int(m.group(1)) if m else -1

    return sorted(cols, key=key)


def load_ossl_Xy(
    spectra_type: str,
    target: str,
    subset: str = "ossl",
    dataset_codes: Optional[List[str]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    chunk_size: int = 50_000,
    spectral_window: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    subset_l = (subset or "ossl").lower()
    if subset_l == "kssl":
        dataset_codes_filter = ["KSSL.SSL"]
    elif subset_l == "ossl":
        dataset_codes_filter = None
    elif subset_l == "custom":
        if not dataset_codes:
            raise ValueError("subset=custom requires dataset_codes.")
        dataset_codes_filter = list(dataset_codes)
    else:
        raise ValueError("subset must be one of: ossl|kssl|custom")

    lab = load_soillab_l1(
        [target], cache_dir=cache_dir, dataset_codes=dataset_codes_filter
    )
    if lab.empty:
        raise ValueError(f"No lab rows found for target={target} subset={subset}.")

    lab[target] = pd.to_numeric(lab[target], errors="coerce")
    lab = lab.dropna(subset=[target])
    if lab.empty:
        raise ValueError(
            f"No non-null numeric values for target={target} subset={subset}."
        )

    lab_small = lab[JOIN_KEYS + [target]].copy()

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    spectral_cols: Optional[List[str]] = None

    for sp_chunk in iter_spectral_chunks(
        spectral_type=spectra_type,
        cache_dir=cache_dir,
        chunk_size=chunk_size,
        dataset_codes_filter=dataset_codes_filter,
    ):
        merged = sp_chunk.merge(lab_small, how="inner", on=JOIN_KEYS, copy=False)
        if merged.empty:
            continue

        if spectral_cols is None:
            candidates = get_spectral_columns(merged, spectra_type)

            def get_spec_val(col_name):
                m = re.search(r"(\d+)", col_name)
                return int(m.group(1)) if m else 0

            window = spectral_window or {}
            min_val = window.get("min", None)
            max_val = window.get("max", None)

            if min_val is not None:
                candidates = [c for c in candidates if get_spec_val(c) >= min_val]
            if max_val is not None:
                candidates = [c for c in candidates if get_spec_val(c) <= max_val]

            spectral_cols = sorted(candidates, key=get_spec_val)

            if not spectral_cols:
                raise ValueError(
                    f"No spectral columns found in range {min_val}-{max_val}"
                )

        merged = merged.dropna(subset=spectral_cols + [target])
        if merged.empty:
            continue

        X_parts.append(merged[spectral_cols].to_numpy(dtype=np.float32, copy=True))
        y_parts.append(merged[target].to_numpy(dtype=np.float32, copy=True))

    if not X_parts:
        raise ValueError(
            f"No merged data found for spectra={spectra_type}, target={target}."
        )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    meta = {
        "spectra_type": spectra_type,
        "subset": subset,
        "dataset_codes_filter": dataset_codes_filter,
    }
    return X, y, meta


def load_limesoda_data(
    dataset_name: str,
    target: str,
    drop_feature_keys: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if LimeSoDa is None:
        raise ImportError("LimeSoDa package is not installed.")

    data = LimeSoDa.load_dataset(dataset_name)["Dataset"]
    if target not in data.columns:
        raise KeyError(f"Target '{target}' not found in dataset '{dataset_name}'")

    all_target_cols = [c for c in data.columns if c.endswith("_target")]

    X_df = data.drop(columns=all_target_cols, errors="ignore")
    if drop_feature_keys:
        X_df = X_df.drop(columns=list(drop_feature_keys), errors="ignore")

    X = X_df.fillna(0).to_numpy(dtype=np.float32)
    y = data[target].to_numpy(dtype=np.float32)

    meta = {
        "spectra_type": "limesoda",
        "subset": "full",
        "dataset_codes_filter": None,
    }
    return X, y, meta


class IdentityTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class SNVTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, eps: float = 1e-8):
        self.eps = float(eps)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        return (X - mu) / (sd + self.eps)


class PLSTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, n_components: int = 10, scale: bool = False):
        self.n_components = int(n_components)
        self.scale = bool(scale)
        self._pls: Optional[PLSRegression] = None

    def fit(self, X, y):
        self._pls = PLSRegression(n_components=self.n_components, scale=self.scale)
        self._pls.fit(X, y)
        return self

    def transform(self, X):
        if self._pls is None:
            raise RuntimeError("PLSTransformer not fitted.")
        return self._pls.transform(X)


def resolve_target_transform(target: str, spec: Optional[str]) -> Optional[str]:
    if spec is None or str(spec).lower() in ("none", "null"):
        return None
    if str(spec).lower() == "log1p":
        return "log1p"
    raise ValueError(f"Unknown target_transform: {spec}")


class Log1pTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self._validate_input(X)
        return self

    def transform(self, X):
        X = np.asarray(X)
        self._validate_input(X)
        return np.log1p(X)

    def inverse_transform(self, X):
        return np.expm1(np.asarray(X))

    def _validate_input(self, X):
        if np.any(X < 0):
            raise ValueError("Log1pTransformer encountered negative values.")


@dataclass
class Experiment:
    name: str
    model: str
    reduce_dim: Optional[str]
    fixed_parameters: Dict[str, Any]
    hyperparameter_grid: Dict[str, Dict[str, Any]]
    final_fit_overrides: Dict[str, Any] = field(default_factory=dict)
    preprocess: Optional[str] = None
    standardize_X: bool = True
    standardize_y: bool = False
    reduce_dim_params: Dict[str, Any] = field(default_factory=dict)
    optimization: Optional[Dict[str, Any]] = None


def _cap_component(n: int, n_features: int, n_train: int) -> int:
    return int(min(max(n, 1), max(1, min(n_features, n_train - 1))))


def build_estimator(
    exp: Experiment,
    params: Dict[str, Any],
    *,
    n_features: int,
    n_train: int,
    random_state: int,
    target_transform: Optional[str],
) -> BaseEstimator:
    reduce_dim = (exp.reduce_dim or "null").lower()
    model_name = exp.model.lower()
    preprocess = (exp.preprocess or "null").lower()

    steps: List[Tuple[str, Any]] = []

    if preprocess in ("null", "none"):
        steps.append(("prep", IdentityTransformer()))
    elif preprocess == "snv":
        steps.append(("prep", SNVTransformer()))
    else:
        raise ValueError(f"Unknown preprocess: {exp.preprocess}")

    steps.append(
        ("x_scaler", StandardScaler() if exp.standardize_X else IdentityTransformer())
    )

    if reduce_dim in ("null", "none"):
        steps.append(("reduce", IdentityTransformer()))
    elif reduce_dim == "pca":
        n_comp = int(params.get("n_pca_components", params.get("n_components", 120)))
        n_comp = _cap_component(n_comp, n_features=n_features, n_train=n_train)
        steps.append(("reduce", PCA(n_components=n_comp, random_state=random_state)))
    elif reduce_dim == "pls":
        n_comp = int(params.get("n_pls_components", params.get("n_components", 20)))
        n_comp = _cap_component(n_comp, n_features=n_features, n_train=n_train)
        steps.append(("reduce", PLSTransformer(n_components=n_comp, scale=False)))

    model = None
    if model_name in ("linear", "lr", "linear_regression"):
        model = LinearRegression()
    elif model_name in ("plsr", "plsregression", "pls_regression"):
        plsr_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(PLSRegression().get_params().keys()):
                plsr_kwargs[k2] = v
        if "n_components" in plsr_kwargs:
            plsr_kwargs["n_components"] = _cap_component(
                plsr_kwargs["n_components"], n_features=n_features, n_train=n_train
            )
        plsr_kwargs["scale"] = False
        model = PLSRegression(**plsr_kwargs)
    elif model_name in ("tabpfn", "tabpfnregressor"):
        tb_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(TabPFNRegressor().get_params().keys()):
                tb_kwargs[k2] = v
        model = TabPFNRegressor(**tb_kwargs)
    elif model_name in ("rf", "random_forest", "randomforest"):
        rf_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(RandomForestRegressor().get_params().keys()):
                rf_kwargs[k2] = v
        rf_kwargs.setdefault("random_state", random_state)
        model = RandomForestRegressor(**rf_kwargs)
    elif model_name in ("ridge", "ridge_regression"):
        ridge_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(Ridge().get_params().keys()):
                ridge_kwargs[k2] = v
        model = Ridge(**ridge_kwargs)
    elif model_name in ("cubist"):
        from cubist import Cubist

        cub_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(Cubist().get_params().keys()):
                cub_kwargs[k2] = v
        model = Cubist(**cub_kwargs)
    elif model_name in ("cnn1d",):
        cnn_kwargs = dict(exp.fixed_parameters or {})
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(CNN1DRegressor().get_params().keys()):
                cnn_kwargs[k2] = v
        cnn_kwargs.setdefault("random_state", random_state)
        model = CNN1DRegressor(**cnn_kwargs)
    else:
        raise ValueError(f"Unknown model: {exp.model}")

    steps.append(("model", model))
    base_est: BaseEstimator = Pipeline(steps)

    if exp.standardize_y:
        base_est = TransformedTargetRegressor(
            regressor=base_est, transformer=StandardScaler()
        )

    if target_transform == "log1p":
        base_est = TransformedTargetRegressor(
            regressor=base_est, transformer=Log1pTransformer()
        )
    elif target_transform is not None:
        raise ValueError(f"Unsupported transform_name: {target_transform}")

    return base_est


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _suggest_from_space(
    trial, name: str, space: Dict[str, Any], hard_high: Optional[int] = None
) -> Any:
    t = str(space["type"]).lower()
    if t == "int":
        low, high = int(space["low"]), int(space["high"])
        if hard_high is not None:
            high = min(high, int(hard_high))
        low = min(low, high)
        return trial.suggest_int(
            name,
            low,
            high,
            log=bool(space.get("log", False)),
            step=int(space.get("step", 1)) if not space.get("log") else 1,
        )
    if t == "float":
        return trial.suggest_float(
            name,
            float(space["low"]),
            float(space["high"]),
            log=bool(space.get("log", False)),
            step=space.get("step"),
        )
    if t == "categorical":
        return trial.suggest_categorical(name, list(space["choices"]))
    if t == "bool":
        return trial.suggest_categorical(name, [False, True])
    raise ValueError(f"Unknown hyperparameter type: {space}")


def _merge_opt_cfg(
    global_opt: Dict[str, Any], exp_opt: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    if not exp_opt:
        return dict(global_opt)
    merged = dict(global_opt)
    merged.update(
        {k: v for k, v in exp_opt.items() if k not in ("sampler_params", "cv")}
    )
    merged["sampler_params"] = {
        **(global_opt.get("sampler_params", {})),
        **(exp_opt.get("sampler_params", {})),
    }
    merged["cv"] = {**(global_opt.get("cv", {})), **(exp_opt.get("cv", {}))}
    return merged


def _make_sampler(opt_cfg: Dict[str, Any], seed: int, exp: Experiment):
    import optuna

    name = (opt_cfg.get("sampler", "TPE") or "TPE").lower()
    params = dict(opt_cfg.get("sampler_params", {}) or {})

    if name == "tpe":
        if "multivariate" in params and len(exp.hyperparameter_grid or {}) < 2:
            params.pop("multivariate", None)
        return optuna.samplers.TPESampler(seed=seed, **params)
    if name in ("bruteforce", "brute_force"):
        return optuna.samplers.BruteForceSampler()
    raise ValueError(f"Unsupported sampler: {opt_cfg.get('sampler')}")


def nested_cv_optuna(
    X: np.ndarray,
    y: np.ndarray,
    *,
    source: str,
    dataset_id: str,
    target: str,
    exp: Experiment,
    opt_cfg: Dict[str, Any],
    random_state: int,
    target_transform: Optional[str],
    oof_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    import optuna

    opt_cfg = _merge_opt_cfg(opt_cfg, exp.optimization)
    cv_cfg = opt_cfg.get("cv", {})
    outer_folds = int(cv_cfg["outer_folds"])
    inner_split = str(cv_cfg.get("inner_split", "nestedcv")).lower()
    n_trials = int(opt_cfg["n_trials"])

    outer_cv = KFold(n_splits=outer_folds, shuffle=True, random_state=random_state)
    n_features = int(X.shape[1])
    oof_pred = np.full(y.shape[0], np.nan, dtype=np.float32)
    oof_true = np.asarray(y, dtype=np.float32)
    rows: List[Dict[str, Any]] = []

    for outer_i, (tr_idx, te_idx) in enumerate(outer_cv.split(X), start=1):
        X_train, X_test = X[tr_idx], X[te_idx]
        y_train, y_test = y[tr_idx], y[te_idx]
        inner_seed = random_state + outer_i

        has_params = bool(exp.hyperparameter_grid) and len(exp.hyperparameter_grid) > 0

        # FAST PATH (Skip inner tuning if no hyperparameters exist)
        if not has_params:
            inner_best_rmse = np.nan
            tune_seconds = 0.0
            study_best_params = {}
        else:
            if inner_split == "nestedcv":
                inner_folds = int(cv_cfg.get("inner_folds", 3))
                inner_cv = KFold(
                    n_splits=inner_folds, shuffle=True, random_state=inner_seed
                )
                inner_train_size = int(
                    X_train.shape[0] * (inner_folds - 1) / inner_folds
                )

                def eval_params(params: Dict[str, Any]) -> float:
                    rmses = []
                    for in_tr, in_va in inner_cv.split(X_train):
                        est = build_estimator(
                            exp=exp,
                            params=params,
                            n_features=n_features,
                            n_train=int(X_train[in_tr].shape[0]),
                            random_state=random_state,
                            target_transform=target_transform,
                        )
                        est.fit(X_train[in_tr], y_train[in_tr])
                        rmses.append(
                            float(
                                np.sqrt(
                                    mean_squared_error(
                                        y_train[in_va], est.predict(X_train[in_va])
                                    )
                                )
                            )
                        )
                    return float(np.mean(rmses))

            elif inner_split == "holdout":
                holdout_fraction = float(cv_cfg.get("holdout_fraction", 0.2))
                n_tr_all = int(X_train.shape[0])
                rng = np.random.RandomState(inner_seed)
                perm = rng.permutation(n_tr_all)
                n_val = max(
                    1, min(int(round(n_tr_all * holdout_fraction)), n_tr_all - 1)
                )
                in_va, in_tr = perm[:n_val], perm[n_val:]
                inner_train_size = int(in_tr.shape[0])

                def eval_params(params: Dict[str, Any]) -> float:
                    est = build_estimator(
                        exp=exp,
                        params=params,
                        n_features=n_features,
                        n_train=inner_train_size,
                        random_state=random_state,
                        target_transform=target_transform,
                    )
                    est.fit(X_train[in_tr], y_train[in_tr])
                    return float(
                        np.sqrt(
                            mean_squared_error(
                                y_train[in_va], est.predict(X_train[in_va])
                            )
                        )
                    )

            max_components = max(1, min(n_features, inner_train_size - 1))

            def objective(trial: optuna.Trial) -> float:
                params = {}
                for pname, space in (exp.hyperparameter_grid or {}).items():
                    hard_high = (
                        max_components
                        if pname
                        in ("n_components", "n_pca_components", "n_pls_components")
                        else (
                            n_features
                            if pname in ("k", "n_features_to_select")
                            else None
                        )
                    )
                    params[pname] = _suggest_from_space(
                        trial, pname, space, hard_high=hard_high
                    )
                return eval_params(params)

            start_tune = time.time()
            sampler = _make_sampler(opt_cfg, seed=random_state, exp=exp)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            tune_seconds = float(time.time() - start_tune)
            study_best_params = dict(study.best_trial.params)
            inner_best_rmse = float(study.best_value)

        # Final fit on entire outer train set
        exp_final_fit = replace(
            exp,
            fixed_parameters={
                **(exp.fixed_parameters or {}),
                **(exp.final_fit_overrides or {}),
            },
        )
        best_est = build_estimator(
            exp=exp_final_fit,
            params=study_best_params,
            n_features=n_features,
            n_train=int(X_train.shape[0]),
            random_state=random_state,
            target_transform=target_transform,
        )

        t0 = time.time()
        best_est.fit(X_train, y_train)
        fit_seconds = float(time.time() - t0)

        t0 = time.time()
        y_pred = best_est.predict(X_test)
        pred_seconds = float(time.time() - t0)

        oof_pred[te_idx] = np.asarray(y_pred, dtype=np.float32).reshape(-1)
        m = compute_metrics(y_test, y_pred)

        rows.append(
            {
                "source": source,
                "dataset_id": dataset_id,
                "target": target,
                "target_transform": target_transform or None,
                "experiment": exp.name,
                "model": exp.model,
                "reduce_dim": exp.reduce_dim or None,
                "preprocess": exp.preprocess or None,
                "outer_fold": int(outer_i),
                "inner_split": inner_split if has_params else None,
                "inner_cv_folds": (
                    cv_cfg.get("inner_folds", None)
                    if inner_split == "nestedcv"
                    else None
                ),
                "inner_holdout_fraction": (
                    cv_cfg.get("holdout_fraction", None)
                    if inner_split == "holdout"
                    else None
                ),
                "n_samples": int(X.shape[0]),
                "n_features": int(n_features),
                "outer_train_n": int(X_train.shape[0]),
                "outer_test_n": int(X_test.shape[0]),
                "inner_best_rmse": inner_best_rmse,
                "rmse": float(m["rmse"]),
                "mae": float(m["mae"]),
                "r2": float(m["r2"]),
                "best_params_json": json.dumps(study_best_params, sort_keys=True),
                "tune_seconds": tune_seconds,
                "fit_seconds": fit_seconds,
                "pred_seconds": pred_seconds,
            }
        )

    if oof_dir is not None:
        oof_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{exp.name}_{source}_{dataset_id}_{target}"
        np.save(oof_dir / f"{stem}_true.npy", oof_true)
        np.save(oof_dir / f"{stem}_pred.npy", oof_pred)

    return rows


def parse_experiments(cfg: Dict[str, Any]) -> List[Experiment]:
    out: List[Experiment] = []
    for e in cfg.get("experiments", []):
        reduce_dim = e.get("reduce_dim", None)
        reduce_dim_params = dict(e.get("reduce_dim_params", {}) or {})
        if str(reduce_dim).lower() == "rfe":
            reduce_dim_params.update(dict(e.get("rfe", {}) or {}))

        hyper_grid = dict(e.get("hyperparameter_grid", {}) or {})
        if (
            str(reduce_dim).lower() == "rfe"
            and "n_features_to_select" not in hyper_grid
        ):
            ks = reduce_dim_params.get("n_features_to_select", [1, 5, 10, 20, 25])
            reduce_dim_params["n_features_to_select"] = ks
            hyper_grid["n_features_to_select"] = {
                "type": "categorical",
                "choices": list(ks),
            }

        out.append(
            Experiment(
                name=str(e["name"]),
                model=str(e["model"]),
                reduce_dim=reduce_dim,
                fixed_parameters=dict(e.get("fixed_parameters", {}) or {}),
                hyperparameter_grid=hyper_grid,
                final_fit_overrides=dict(e.get("final_fit_overrides", {}) or {}),
                preprocess=e.get("preprocess", cfg.get("preprocess", None)),
                standardize_X=bool(
                    e.get("standardize_X", cfg.get("standardize_X", True))
                ),
                standardize_y=bool(
                    e.get("standardize_y", cfg.get("standardize_y", False))
                ),
                reduce_dim_params=reduce_dim_params,
                optimization=dict(e.get("optimization", {}) or {}) or None,
            )
        )
    return out


def print_summary_table(df: pd.DataFrame) -> None:
    console = Console()
    group_cols = [
        "source",
        "dataset_id",
        "target",
        "target_transform",
        "experiment",
        "preprocess",
        "reduce_dim",
        "model",
        "inner_split",
    ]
    agg = (
        df.groupby(group_cols)
        .agg(
            folds=("outer_fold", "count"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
        .reset_index()
        .sort_values(["source", "dataset_id", "target", "rmse_mean"])
    )

    table = Table(title="Benchmark Summary")
    for c in [
        "source",
        "dataset_id",
        "target",
        "target_transform",
        "experiment",
        "model",
        "reduce_dim",
        "folds",
        "rmse",
        "r2",
        "mae",
    ]:
        table.add_column(c, overflow="fold")

    for _, r in agg.iterrows():
        table.add_row(
            str(r["source"]),
            str(r["dataset_id"]),
            str(r["target"]),
            str(r["target_transform"]),
            str(r["experiment"]),
            str(r["model"]),
            str(r["reduce_dim"]),
            str(int(r["folds"])),
            (
                f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}"
                if not pd.isna(r["rmse_std"])
                else f"{r['rmse_mean']:.4f}"
            ),
            (
                f"{r['r2_mean']:.4f} ± {r['r2_std']:.4f}"
                if not pd.isna(r["r2_std"])
                else f"{r['r2_mean']:.4f}"
            ),
            (
                f"{r['mae_mean']:.4f} ± {r['mae_std']:.4f}"
                if not pd.isna(r["mae_std"])
                else f"{r['mae_mean']:.4f}"
            ),
        )
    console.print(table)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=str, help="Path to YAML config.")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    console = Console()
    random_state = int(cfg.get("random_state", 42))
    results_dir = Path(cfg.get("results_dir", "results/benchmark")).expanduser()
    oof_dir = results_dir / "oof_predictions"

    for d in (results_dir, oof_dir):
        d.mkdir(parents=True, exist_ok=True)

    opt_cfg = cfg.get("optimization")
    if not opt_cfg:
        raise ValueError("Missing `optimization` section in config.")
    if not cfg.get("datasets"):
        raise ValueError("Missing `datasets` list in config.")

    experiments = parse_experiments(cfg)
    all_rows: List[Dict[str, Any]] = []

    for ds in cfg["datasets"]:
        source = str(ds.get("source", "ossl")).lower()
        target = str(ds["target"])
        target_transform = resolve_target_transform(
            target, ds.get("target_transform", None)
        )

        console.rule(f"source={source} target={target}")

        if source == "limesoda":
            dataset_name = ds.get("dataset", ds.get("dataset_id"))
            dataset_id = dataset_name
            drop_feature_keys = cfg.get("drop_feature_keys", [])
            X, y, meta = load_limesoda_data(
                dataset_name, target, drop_feature_keys=drop_feature_keys
            )
        elif source == "ossl":
            spectra_type = str(ds["spectra_type"]).lower()
            subset = str(ds.get("subset", "ossl")).lower()
            dataset_id = str(ds.get("dataset_id", f"{spectra_type}_{subset}"))
            X, y, meta = load_ossl_Xy(
                spectra_type=spectra_type,
                target=target,
                subset=subset,
                dataset_codes=ds.get("dataset_codes", None),
                cache_dir=cfg.get("cache_dir", None),
                chunk_size=int(cfg.get("chunk_size", 50_000)),
                spectral_window=ds.get("spectral_window"),
            )
        else:
            raise ValueError(f"Unknown data source in config: {source}")

        console.print(
            f"Loaded X,y: n={X.shape[0]} p={X.shape[1]} (transform={target_transform or 'none'})"
        )

        for exp in experiments:
            console.print(
                f"Running: exp={exp.name} model={exp.model} reduce_dim={exp.reduce_dim}"
            )
            rows = nested_cv_optuna(
                X=X,
                y=y,
                source=source,
                dataset_id=dataset_id,
                target=target,
                exp=exp,
                opt_cfg=opt_cfg,
                random_state=random_state,
                target_transform=target_transform,
                oof_dir=oof_dir,
            )
            for r in rows:
                r.update(meta)
            all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = results_dir / f"benchmark_cv_{ts}_{os.urandom(4).hex()}.csv"
    df.to_csv(out_csv, index=False)

    console.rule("Summary")
    print_summary_table(df)
    console.print(f"Saved results to: {out_csv.resolve()}")


if __name__ == "__main__":
    main()
