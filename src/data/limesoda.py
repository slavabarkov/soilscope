from typing import Any, Dict, List, Optional, Tuple

import LimeSoDa
import numpy as np


def load_limesoda_data(
    dataset_name: str,
    target: str,
    drop_feature_keys: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:

    data = LimeSoDa.load_dataset(dataset_name)["Dataset"]
    if target not in data.columns:
        raise KeyError(f"Target '{target}' not found in dataset '{dataset_name}'")

    all_target_cols = [c for c in data.columns if c.endswith("_target")]

    X_df = data.drop(columns=all_target_cols, errors="ignore")
    if drop_feature_keys:
        X_df = X_df.drop(columns=list(drop_feature_keys), errors="ignore")

    X = X_df.fillna(0).to_numpy(dtype=np.float32)
    y = data[target].to_numpy(dtype=np.float32)

    return X, y
