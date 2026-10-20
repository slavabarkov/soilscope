import argparse
import json
import os
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import yaml
from cubist import Cubist
from rich.console import Console
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

from src.data import load_limesoda_data, load_ossl_data
from src.model import CNN1DRegressor
from src.transform import Log1pTransformer, PLSTransformer, SNVTransformer

TABPFN_MODEL_VERSIONS: Dict[str, ModelVersion] = {
    "tabpfn": ModelVersion.V3,
    "tabpfn_v2_5": ModelVersion.V2_5,
    "tabpfn_v2_6": ModelVersion.V2_6,
    "tabpfn_v3": ModelVersion.V3,
}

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
    optimization: Optional[Dict[str, Any]] = None


def build_estimator(
    exp: Experiment,
    params: Dict[str, Any],
    *,
    n_features: int,
    n_train: int,
    random_state: int,
    target_transform: Optional[str],
) -> BaseEstimator:
    # Build the estimator pipeline based on the experiment configuration
    steps: List[Tuple[str, Any]] = []

    # Preprocessing of spectra
    if exp.preprocess == "snv":
        steps.append(("prep", SNVTransformer()))
    elif exp.preprocess is not None:
        raise ValueError(f"Unknown preprocessing: {exp.preprocess}")

    # Standardize features
    if exp.standardize_X:
        steps.append(("x_scaler", StandardScaler()))

    # Dimensionality reduction
    # Helper to cap n_components when it is higher than sample size or feature size
    _cap_n_components = lambda n: int(max(1, min(n, n_features, n_train - 1)))

    if exp.reduce_dim == "pca":
        n_components = int(params["n_components"])
        n_components = _cap_n_components(n_components)
        steps.append(
            ("reduce", PCA(n_components=n_components, random_state=random_state))
        )
    elif exp.reduce_dim == "pls":
        n_components = int(params["n_components"])
        n_components = _cap_n_components(n_components)
        steps.append(("reduce", PLSTransformer(n_components=n_components, scale=False)))
    elif exp.reduce_dim is not None:
        raise ValueError(f"Unknown dimensionality reduction: {exp.reduce_dim}")

    # Helper to pass only accepted kwargs to the estimator constructor and ignore the others,
    # e.g., do not pass dimensionality reduction kwargs that are also defined in the hyperparameter grid
    def _update_kwargs(est_cls, kwargs):
        kwargs_updated = dict(kwargs)
        for k, v in params.items():
            k2 = k.replace("model__", "", 1) if k.startswith("model__") else k
            if k2 in set(est_cls().get_params().keys()):
                kwargs_updated[k2] = v
        return kwargs_updated

    model = None
    model_name = exp.model.lower()
    if model_name == "linear_regression":
        model = LinearRegression()
    elif model_name == "plsr":
        model_kwargs = dict(exp.fixed_parameters or {})
        model_kwargs["scale"] = False
        model_kwargs = _update_kwargs(PLSRegression, model_kwargs)
        # PLSR includes dimensionality reduction, so we also cap n_components
        n_components = int(model_kwargs["n_components"])
        n_components = _cap_n_components(n_components)
        model_kwargs["n_components"] = n_components
        model = PLSRegression(**model_kwargs)
    elif model_name in TABPFN_MODEL_VERSIONS:
        model_kwargs = dict(exp.fixed_parameters or {})
        model_kwargs = _update_kwargs(TabPFNRegressor, model_kwargs)
        model = TabPFNRegressor.create_default_for_version(
            TABPFN_MODEL_VERSIONS[model_name], **model_kwargs
        )
    elif model_name == "rf":
        model_kwargs = dict(exp.fixed_parameters or {})
        model_kwargs = _update_kwargs(RandomForestRegressor, model_kwargs)
        if "random_state" not in model_kwargs:
            model_kwargs["random_state"] = random_state
        model = RandomForestRegressor(**model_kwargs)
    elif model_name == "cubist":
        model_kwargs = dict(exp.fixed_parameters or {})
        model_kwargs = _update_kwargs(Cubist, model_kwargs)
        model = Cubist(**model_kwargs)
    elif model_name == "cnn1d":
        model_kwargs = dict(exp.fixed_parameters or {})
        model_kwargs = _update_kwargs(CNN1DRegressor, model_kwargs)
        if "random_state" not in model_kwargs:
            model_kwargs["random_state"] = random_state
        model = CNN1DRegressor(**model_kwargs)
    else:
        raise ValueError(f"Unknown model: {exp.model}")

    steps.append(("model", model))
    base_estimator: BaseEstimator = Pipeline(steps)

    if exp.standardize_y:
        base_estimator = TransformedTargetRegressor(
            regressor=base_estimator,
            transformer=StandardScaler(),
        )

    if target_transform == "log1p":
        base_estimator = TransformedTargetRegressor(
            regressor=base_estimator,
            transformer=Log1pTransformer(),
        )
    elif target_transform is not None:
        raise ValueError(f"Unsupported target transform: {target_transform}")

    return base_estimator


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


def _make_sampler(opt_cfg: Dict[str, Any], seed: int, exp: Experiment):
    sampler_name = opt_cfg.get("sampler", "tpe").lower()
    params = dict(opt_cfg.get("sampler_params", {}) or {})

    if sampler_name == "tpe":
        if "multivariate" in params and len(exp.hyperparameter_grid or {}) < 2:
            params.pop("multivariate", None)
        return optuna.samplers.TPESampler(seed=seed, **params)

    if sampler_name == "bruteforce":
        return optuna.samplers.BruteForceSampler()

    else:
        raise ValueError(f"Unsupported sampler: {opt_cfg.get('sampler')}")


def nested_cv_optuna(
    X: np.ndarray,
    y: np.ndarray,
    *,
    source: str,
    dataset_id: str,
    spectra_type: str,
    target: str,
    exp: Experiment,
    opt_cfg: Dict[str, Any],
    random_state: int,
    target_transform: Optional[str],
    oof_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:

    # Helper to merge global config with the experiment config, including some nested dicts
    def _merge_opt_cfg(global_opt, exp_opt):
        merged = global_opt | exp_opt
        for key in ("sampler_params", "cv"):
            if key in global_opt and key in exp_opt:
                merged[key] = global_opt[key] | exp_opt[key]
        return merged

    opt_cfg = _merge_opt_cfg(opt_cfg, exp.optimization) if exp.optimization else opt_cfg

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
                    # We want to cap n_components for dimensionality reduction
                    # since we only want Optuna to suggest valid values
                    hard_high = max_components if pname in ("n_components") else None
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
        if spectra_type is not None:
            stem = f"{exp.name}_{dataset_id}_{spectra_type}_{target}"
        else:
            stem = f"{exp.name}_{dataset_id}_{target}"

        np.save(oof_dir / f"{stem}_true.npy", oof_true)
        np.save(oof_dir / f"{stem}_pred.npy", oof_pred)

    return rows


def parse_experiments(cfg: Dict[str, Any]) -> List[Experiment]:
    out: List[Experiment] = []
    for e in cfg.get("experiments", []):
        out.append(
            Experiment(
                name=str(e["name"]),
                model=str(e["model"]),
                reduce_dim=e.get("reduce_dim", None),
                fixed_parameters=dict(e.get("fixed_parameters", {}) or {}),
                hyperparameter_grid=dict(e.get("hyperparameter_grid", {}) or {}),
                final_fit_overrides=dict(e.get("final_fit_overrides", {}) or {}),
                preprocess=e.get("preprocess", cfg.get("preprocess", None)),
                standardize_X=bool(
                    e.get("standardize_X", cfg.get("standardize_X", True))
                ),
                standardize_y=bool(
                    e.get("standardize_y", cfg.get("standardize_y", False))
                ),
                optimization=dict(e.get("optimization", {}) or {}) or None,
            )
        )
    return out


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
        source = str(ds.get("source")).lower()
        target = str(ds["target"])

        target_transform = ds.get("target_transform", None)

        console.rule(f"source={source} target={target}")

        if source == "limesoda":
            dataset_id = ds.get("dataset_id")
            spectra_type = None
            subset = None

            drop_feature_keys = cfg.get("drop_feature_keys", [])
            X, y = load_limesoda_data(
                dataset_id, target, drop_feature_keys=drop_feature_keys
            )

            meta = {
                "spectra_type": spectra_type,
                "subset": subset,
            }
        elif source == "ossl":
            spectra_type = str(ds["spectra_type"]).lower()
            subset = str(ds.get("subset", "ossl")).lower()
            dataset_id = str(ds.get("dataset_id", f"{spectra_type}_{subset}"))
            X, y, meta = load_ossl_data(
                spectra_type=spectra_type,
                target=target,
                subset=subset,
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
                spectra_type=spectra_type,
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
    console.print(f"Saved results to: {out_csv.resolve()}")


if __name__ == "__main__":
    main()
