"""Structural Causal Model (SCM) learner with automatic Linear vs. Nonlinear selection and residual abduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

from causal_twin.schemas import CausalGraphResult, DatasetBundle


@dataclass
class NodeMechanism:
    node: str
    parents_lag0: List[str]
    parents_lagged: List[Tuple[str, int]]
    include_self_lag: bool
    feature_names: List[Tuple[str, int]]
    model_type: str
    model: Any
    val_r2: float
    val_mae: float
    residual_std: float
    residuals: np.ndarray
    min_val: float
    max_val: float


@dataclass
class StructuralCausalModel:
    scenario_id: str
    nodes: List[str]
    topo_order: List[str]
    max_lag: int
    mechanisms: Dict[str, NodeMechanism]
    feature_means: Dict[str, float]
    feature_stds: Dict[str, float]
    abducted_residuals: Dict[str, np.ndarray] = field(default_factory=dict)

    def summary(self) -> Dict[str, Dict[str, Any]]:
        return {
            n: {
                "model_type": m.model_type,
                "val_r2": round(m.val_r2, 4),
                "val_mae": round(m.val_mae, 4),
                "residual_std": round(m.residual_std, 4),
                "n_parents": len(m.feature_names),
            }
            for n, m in self.mechanisms.items()
        }


def _topological_lag0_order(nodes: List[str], graph: CausalGraphResult) -> List[str]:
    G0 = nx.DiGraph()
    G0.add_nodes_from(nodes)
    for edge in graph.edges:
        if edge.lag == 0 and edge.source != edge.target:
            if not nx.has_path(G0, edge.target, edge.source):
                G0.add_edge(edge.source, edge.target)
    return list(nx.topological_sort(G0))


def fit_scm(bundle: DatasetBundle, graph: CausalGraphResult) -> StructuralCausalModel:
    """Fit per-node structural equations f_i(Pa_i) with Ridge vs. HistGradientBoosting selection."""
    df = pd.DataFrame(bundle.records)
    nodes = [v.name for v in bundle.variables if v.name in df.columns]
    var_bounds = {v.name: (v.min_val, v.max_val) for v in bundle.variables}
    df = df[nodes].astype(float)
    n_rows = len(df)
    max_lag = max([e.lag for e in graph.edges], default=1)
    max_lag = max(1, max_lag)

    topo_order = _topological_lag0_order(nodes, graph)
    means = {c: float(df[c].mean()) for c in nodes}
    stds = {c: max(1e-6, float(df[c].std())) for c in nodes}

    # Build lagged parent lists per node
    parents_map: Dict[str, List[Tuple[str, int]]] = {n: [] for n in nodes}
    for e in graph.edges:
        if e.target in parents_map and (e.source, e.lag) not in parents_map[e.target]:
            parents_map[e.target].append((e.source, e.lag))

    # Time-ordered 75/25 split for structural equation model selection
    start_idx = max_lag
    valid_indices = np.arange(start_idx, n_rows)
    split = int(len(valid_indices) * 0.75)
    train_idx = valid_indices[:split]
    val_idx = valid_indices[split:]

    mechanisms: Dict[str, NodeMechanism] = {}
    abducted_residuals: Dict[str, np.ndarray] = {}
    arr_dict = {c: df[c].to_numpy(dtype=float) for c in nodes}

    for node in topo_order:
        parent_pairs = list(parents_map[node])
        # Include self lag-1 for temporal continuity unless node is purely exogenous/constant
        include_self = (node, 1) not in parent_pairs
        feature_pairs = parent_pairs + ([(node, 1)] if include_self else [])

        # Build design matrix X across all valid rows
        cols = []
        for src, lag in feature_pairs:
            cols.append(arr_dict[src][valid_indices - lag])
        X_all = np.column_stack(cols)
        y_all = arr_dict[node][valid_indices]

        X_tr, y_tr = X_all[:split], y_all[:split]
        X_va, y_va = X_all[split:], y_all[split:]

        # Candidate 1: Ridge linear SCM
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_tr, y_tr)
        pred_ridge = ridge.predict(X_va)
        r2_ridge = float(r2_score(y_va, pred_ridge)) if np.std(y_va) > 1e-8 else 0.0
        mae_ridge = float(mean_absolute_error(y_va, pred_ridge))

        # Candidate 2: Nonlinear HistGradientBoosting SCM
        hgb = HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=40,
            learning_rate=0.08,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=42,
        )
        hgb.fit(X_tr, y_tr)
        pred_hgb = hgb.predict(X_va)
        r2_hgb = float(r2_score(y_va, pred_hgb)) if np.std(y_va) > 1e-8 else 0.0
        mae_hgb = float(mean_absolute_error(y_va, pred_hgb))

        # Select nonlinear only when it clearly improves held-out accuracy and generalizes positively
        if r2_hgb > 0.25 and r2_hgb > r2_ridge + 0.035 and mae_hgb < mae_ridge:
            chosen_type = "HistGradientBoosting"
            best_model = HistGradientBoostingRegressor(
                max_depth=3,
                max_iter=40,
                learning_rate=0.08,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=42,
            ).fit(X_all, y_all)
            val_r2, val_mae = r2_hgb, mae_hgb
            val_resid = y_va - pred_hgb
        else:
            chosen_type = "LinearRidge"
            best_model = Ridge(alpha=1.0).fit(X_all, y_all)
            val_r2, val_mae = r2_ridge, mae_ridge
            val_resid = y_va - pred_ridge

        full_resid = y_all - best_model.predict(X_all)
        # Pad abducted residuals to match full length n_rows
        padded_resid = np.zeros(n_rows, dtype=float)
        padded_resid[start_idx:] = full_resid
        abducted_residuals[node] = padded_resid

        lo, hi = var_bounds.get(node, (float(df[node].min()), float(df[node].max())))
        mechanisms[node] = NodeMechanism(
            node=node,
            parents_lag0=[s for s, l in parent_pairs if l == 0],
            parents_lagged=[(s, l) for s, l in parent_pairs if l > 0],
            include_self_lag=include_self,
            feature_names=feature_pairs,
            model_type=chosen_type,
            model=best_model,
            val_r2=val_r2,
            val_mae=val_mae,
            residual_std=float(np.std(val_resid)) if len(val_resid) > 2 else float(np.std(full_resid)),
            residuals=val_resid if len(val_resid) >= 10 else full_resid,
            min_val=lo,
            max_val=hi,
        )

    return StructuralCausalModel(
        scenario_id=bundle.scenario_id,
        nodes=nodes,
        topo_order=topo_order,
        max_lag=max_lag,
        mechanisms=mechanisms,
        feature_means=means,
        feature_stds=stds,
        abducted_residuals=abducted_residuals,
    )
