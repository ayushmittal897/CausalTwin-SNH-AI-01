"""Baseline methods for rigorous comparison against CausalTwin.

Baselines:
1. CorrelationOnlyBaseline: Thresholded Pearson correlation + naive linear adjustment.
2. GrangerOnlyBaseline: Pairwise Granger causality (lagged only; misses contemporaneous DAG & orientation).
3. PredictiveSHAPProxyBaseline: Black-box HistGradientBoosting target predictor + permutation importance.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from statsmodels.tsa.stattools import grangercausalitytests

from causal_twin.schemas import DatasetBundle, InterventionSpec


def correlation_baseline_edges(bundle: DatasetBundle, threshold: float = 0.40) -> Set[Tuple[str, str]]:
    """Undirected correlation pairs mapped to arbitrary variable pairs (fails orientation & confounding)."""
    df = pd.DataFrame(bundle.records)
    names = [v.name for v in bundle.variables if v.name in df.columns]
    corr = df[names].corr().fillna(0.0)
    target = bundle.target_variable
    edges: Set[Tuple[str, str]] = set()
    for a in names:
        for b in names:
            if a != b and abs(corr.loc[a, b]) >= threshold:
                # Naive heuristic: orient toward target if b==target, else alphabetical
                if b == target or (a != target and a < b):
                    edges.add((a, b))
    return edges


def granger_baseline_edges(bundle: DatasetBundle, max_lag: int = 2, alpha: float = 0.05) -> Set[Tuple[str, str]]:
    """Pairwise Granger causality baseline (misses lag-0 edges and suffers from indirect confounding)."""
    df = pd.DataFrame(bundle.records)
    names = [v.name for v in bundle.variables if v.name in df.columns]
    edges: Set[Tuple[str, str]] = set()
    for src in names:
        if df[src].std() < 1e-8:
            continue
        for tgt in names:
            if src == tgt or df[tgt].std() < 1e-8:
                continue
            data = df[[tgt, src]].to_numpy(dtype=float)
            try:
                res = grangercausalitytests(data, maxlag=max_lag)
                min_p = min(res[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1))
                if min_p <= alpha:
                    edges.add((src, tgt))
            except Exception:
                continue
    return edges


def predictive_shap_baseline_predict_intervention(
    bundle: DatasetBundle,
    anchor_step: int,
    horizon: int,
    interventions: List[InterventionSpec],
) -> float:
    """Naive observational ML baseline: predicts target directly from all features without graph surgery."""
    df = pd.DataFrame(bundle.records)
    target = bundle.target_variable
    feature_cols = [v.name for v in bundle.variables if v.name != target and v.name in df.columns]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

    model = HistGradientBoostingRegressor(max_depth=4, max_iter=60, random_state=42)
    model.fit(X, y)

    # Naive observational intervention replaces intervened column directly without propagating downstream mediators!
    iv_map = {iv.variable: iv.value for iv in interventions}
    preds = []
    for h in range(max(0, horizon - 3), horizon):
        t = min(len(bundle.records) - 1, anchor_step + h)
        row = {col: bundle.records[t][col] for col in feature_cols}
        for k, v in iv_map.items():
            if k in row:
                row[k] = v
        x_in = np.asarray([row[c] for c in feature_cols], dtype=float).reshape(1, -1)
        preds.append(float(model.predict(x_in)[0]))
    return float(np.mean(preds))


def predictive_baseline_top_lever(bundle: DatasetBundle) -> str:
    """Return the variable ranked highest by observational permutation importance (prone to spurious symptoms)."""
    df = pd.DataFrame(bundle.records)
    target = bundle.target_variable
    feature_cols = [v.name for v in bundle.variables if v.name != target and v.name in df.columns]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    model = Ridge(alpha=1.0).fit(X, y)
    imp = permutation_importance(model, X, y, n_repeats=8, random_state=42)
    best_idx = int(np.argmax(imp.importances_mean))
    return feature_cols[best_idx]
