import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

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


def load_ossl_data(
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
    else:
        raise ValueError("subset must be one of: ossl|kssl")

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
    }
    return X, y, meta
