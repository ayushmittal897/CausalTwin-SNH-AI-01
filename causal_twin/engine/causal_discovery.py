"""Hybrid Temporal Causal Discovery Engine.

Combines:
1. Lagged VAR residualization to remove temporal autocorrelation & cross-lag confounding.
2. DirectLiNGAM non-Gaussian entropy asymmetry to orient contemporaneous (lag-0) causal edges.
3. Regularized Lasso + OLS t-test pruning for sparse DAG construction.
4. Block-bootstrap stability estimation for edge confidence scores.
5. Spurious correlation & common-confounder detection.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LassoCV, Ridge

from causal_twin.config import DEFAULT_ENGINE_CONFIG, EngineConfig
from causal_twin.schemas import CausalEdge, CausalGraphResult, DatasetBundle, SpuriousPair


def _entropy_approx(u: np.ndarray) -> float:
    """Maximum-entropy approximation (Hyvarinen, 1998) for DirectLiNGAM orientation."""
    std = np.std(u)
    if std < 1e-9:
        return 0.0
    z = (u - np.mean(u)) / std
    k1 = 79.047
    k2 = 7.4129
    gamma = 0.37457
    t1 = np.mean(np.log(np.cosh(z))) - gamma
    t2 = np.mean(z * np.exp(-(z**2) / 2.0))
    negentropy = k1 * (t1**2) + k2 * (t2**2)
    return 0.5 * np.log(2.0 * np.pi * np.e) - negentropy


def _direct_lingam_order(residuals: np.ndarray, names: List[str], sink_node: str | None = None) -> List[int]:
    """Estimate causal ordering of contemporaneous variables via DirectLiNGAM asymmetry."""
    n_vars = residuals.shape[1]
    remaining = list(range(n_vars))
    sink_idx = names.index(sink_node) if sink_node and sink_node in names else None
    order: List[int] = []
    X = residuals.copy()
    # Normalize columns
    stds = np.std(X, axis=0)
    stds[stds < 1e-8] = 1.0
    X = (X - np.mean(X, axis=0)) / stds

    while len(remaining) > 1:
        candidates = [j for j in remaining if j != sink_idx] if (sink_idx in remaining and len(remaining) > 1) else remaining
        best_j = candidates[0]
        best_score = -np.inf
        for j in candidates:
            xj = X[:, j]
            var_j = float(np.var(xj))
            if var_j < 1e-10:
                score = 0.0
            else:
                # Independence score M(j): sum of negative mutual info proxies with residuals r_i^(j)
                m_score = 0.0
                for i in remaining:
                    if i == j:
                        continue
                    xi = X[:, i]
                    cov_ij = float(np.cov(xi, xj, ddof=0)[0, 1])
                    beta = cov_ij / var_j
                    ri_given_j = xi - beta * xj

                    cov_ji = cov_ij
                    var_i = float(np.var(xi))
                    alpha = cov_ji / max(var_i, 1e-10)
                    rj_given_i = xj - alpha * xi

                    mi_j_to_i = _entropy_approx(xj) + _entropy_approx(ri_given_j) - _entropy_approx(xi)
                    mi_i_to_j = _entropy_approx(xi) + _entropy_approx(rj_given_i) - _entropy_approx(xj)
                    diff = mi_i_to_j - mi_j_to_i
                    m_score += min(0.0, diff) ** 2 * (-1.0) + max(0.0, diff)
                score = m_score
            if score > best_score:
                best_score = score
                best_j = j

        order.append(best_j)
        remaining.remove(best_j)
        # Regress out best_j from remaining variables
        xj = X[:, best_j]
        var_j = max(float(np.var(xj)), 1e-10)
        for i in remaining:
            beta = float(np.cov(X[:, i], xj, ddof=0)[0, 1]) / var_j
            X[:, i] = X[:, i] - beta * xj
            s = np.std(X[:, i])
            if s > 1e-8:
                X[:, i] = (X[:, i] - np.mean(X[:, i])) / s

    if remaining:
        order.append(remaining[0])
    return order


def _build_lagged_matrices(df_std: pd.DataFrame, max_lag: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Return current Y matrix and list of lagged matrices [X_{t-1}, ..., X_{t-L}]."""
    arr = df_std.to_numpy(dtype=float)
    n_rows = arr.shape[0]
    y = arr[max_lag:]
    lags = [arr[max_lag - lag : n_rows - lag] for lag in range(1, max_lag + 1)]
    return y, lags


def _fit_target_equations(
    Y: np.ndarray,
    lags: List[np.ndarray],
    order: List[int],
    names: List[str],
    cfg: EngineConfig,
    cached_alphas: Dict[str, float] | None = None,
) -> Tuple[Dict[Tuple[str, str, int], Tuple[float, float]], Dict[str, float]]:
    """Fit sparse regularized parent selection respecting topological lag-0 ordering."""
    n_samples, n_vars = Y.shape
    pos_in_order = {idx: pos for pos, idx in enumerate(order)}
    edges: Dict[Tuple[str, str, int], Tuple[float, float]] = {}
    used_alphas: Dict[str, float] = {}

    for target_idx in range(n_vars):
        target_name = names[target_idx]
        candidate_cols: List[np.ndarray] = []
        candidate_meta: List[Tuple[str, int]] = []

        # Contemporaneous predecessors in LiNGAM causal order (guarantees acyclicity)
        for src_idx in range(n_vars):
            if pos_in_order[src_idx] < pos_in_order[target_idx]:
                candidate_cols.append(Y[:, src_idx])
                candidate_meta.append((names[src_idx], 0))

        # Lagged predictors (all variables including self autoregressive term, though self-loops are excluded from output DAG)
        for lag_idx, lag_mat in enumerate(lags, start=1):
            for src_idx in range(n_vars):
                candidate_cols.append(lag_mat[:, src_idx])
                candidate_meta.append((names[src_idx], lag_idx))

        if not candidate_cols:
            continue

        X_cand = np.column_stack(candidate_cols)
        y_vec = Y[:, target_idx]
        if np.std(y_vec) < 1e-8:
            continue

        # Lasso screening (CV once on full sample, fast fixed-alpha Lasso in bootstrap)
        if cached_alphas and target_name in cached_alphas:
            alpha_val = cached_alphas[target_name]
            lasso = Lasso(alpha=alpha_val, max_iter=5000)
            lasso.fit(X_cand, y_vec)
        else:
            lasso = LassoCV(cv=min(5, max(3, n_samples // 40)), random_state=cfg.random_seed, max_iter=5000)
            lasso.fit(X_cand, y_vec)
            alpha_val = min(max(float(lasso.alpha_), cfg.lasso_alpha * 0.5), 0.045)
            if alpha_val < float(lasso.alpha_):
                lasso = Lasso(alpha=alpha_val, max_iter=5000).fit(X_cand, y_vec)
        used_alphas[target_name] = alpha_val

        selected = [
            i
            for i, coef in enumerate(lasso.coef_)
            if abs(coef) >= cfg.min_edge_strength * 0.70 and candidate_meta[i][0] != target_name
        ]

        # Keep autoregressive lag terms during OLS refit to control for serial correlation
        autoreg_indices = [i for i, meta in enumerate(candidate_meta) if meta[0] == target_name]
        fit_indices = sorted(set(selected) | set(autoreg_indices))
        if not selected:
            continue

        X_fit = X_cand[:, fit_indices]
        X_design = np.column_stack([np.ones(n_samples), X_fit])
        # Small ridge stabilization against collinearity
        ridge_pen = 1e-4 * np.eye(X_design.shape[1])
        ridge_pen[0, 0] = 0.0
        beta = np.linalg.solve(X_design.T @ X_design + ridge_pen, X_design.T @ y_vec)
        resid = y_vec - X_design @ beta
        dof = max(1, n_samples - X_design.shape[1])
        sigma2 = float(np.sum(resid**2)) / dof
        cov_beta = sigma2 * np.linalg.pinv(X_design.T @ X_design + ridge_pen)
        se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))

        for local_pos, orig_idx in enumerate(fit_indices):
            src_name, lag = candidate_meta[orig_idx]
            if src_name == target_name:
                continue
            w = float(beta[local_pos + 1])
            t_stat = abs(w) / float(se[local_pos + 1])
            p_val = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=dof)))
            if abs(w) >= cfg.min_edge_strength and p_val <= cfg.alpha_partial_corr:
                edges[(src_name, target_name, lag)] = (w, p_val)

    return edges, used_alphas


def discover_causal_graph(bundle: DatasetBundle, cfg: EngineConfig = DEFAULT_ENGINE_CONFIG) -> CausalGraphResult:
    """Discover a temporal causal DAG, edge confidences, and spurious correlations."""
    t0 = time.perf_counter()
    df = pd.DataFrame(bundle.records)
    names = [v.name for v in bundle.variables if v.name in df.columns]
    df = df[names].astype(float)

    # Raw Pearson correlation matrix
    corr_df = df.corr().fillna(0.0)
    correlation_matrix = {
        a: {b: round(float(corr_df.loc[a, b]), 4) for b in names} for a in names
    }

    # Standardize for discovery
    means = df.mean()
    stds = df.std().replace(0.0, 1.0)
    df_std = (df - means) / stds

    max_lag = min(cfg.max_lag, max(1, len(df_std) // 25))
    Y, lags = _build_lagged_matrices(df_std, max_lag)

    # Step 1: VAR residualization for contemporaneous non-Gaussian ordering
    X_lags = np.hstack(lags)
    var_model = Ridge(alpha=2.0)
    var_model.fit(X_lags, Y)
    innovations = Y - var_model.predict(X_lags)

    # Step 2: DirectLiNGAM ordering on innovations (lag-0 sink prior on designated target outcome)
    order = _direct_lingam_order(innovations, names, sink_node=bundle.target_variable)

    # Step 3: Sparse parent selection on full data
    base_edges, cached_alphas = _fit_target_equations(Y, lags, order, names, cfg)

    # Step 4: Block-bootstrap stability estimation
    rng = np.random.default_rng(cfg.random_seed)
    n_samples = Y.shape[0]
    block_len = max(6, min(16, n_samples // 12))
    edge_hits: Dict[Tuple[str, str, int], int] = {k: 0 for k in base_edges}
    edge_weights_boot: Dict[Tuple[str, str, int], List[float]] = {k: [] for k in base_edges}

    for _ in range(cfg.n_bootstrap):
        # Circular block bootstrap indices
        n_blocks = int(np.ceil(n_samples / block_len))
        starts = rng.integers(0, n_samples, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % n_samples) for s in starts])[:n_samples]
        Y_b = Y[idx]
        lags_b = [lag_m[idx] for lag_m in lags]
        boot_edges, _ = _fit_target_equations(Y_b, lags_b, order, names, cfg, cached_alphas=cached_alphas)
        for k in base_edges:
            if k in boot_edges:
                edge_hits[k] += 1
                edge_weights_boot[k].append(boot_edges[k][0])

    # Assemble validated edges
    causal_edges: List[CausalEdge] = []
    G = nx.DiGraph()
    G.add_nodes_from(names)

    for (src, tgt, lag), (w, p_val) in sorted(base_edges.items(), key=lambda kv: abs(kv[1][0]), reverse=True):
        conf = max(0.35, edge_hits[(src, tgt, lag)] / max(1, cfg.n_bootstrap))
        if conf < cfg.bootstrap_threshold and abs(w) < 0.25:
            continue
        # Ensure lag-0 graph remains strictly acyclic
        if lag == 0 and nx.has_path(G, tgt, src):
            continue
        G.add_edge(src, tgt, weight=w, lag=lag)
        orient_method = "temporal_precedence" if lag > 0 else "non_gaussian_lingam"
        causal_edges.append(
            CausalEdge(
                source=src,
                target=tgt,
                lag=lag,
                weight=round(w, 4),
                abs_weight=round(abs(w), 4),
                confidence=round(conf, 3),
                p_value=round(p_val, 6),
                orientation_method=orient_method,
                pearson_corr=round(correlation_matrix[src][tgt], 4),
                is_direct=True,
            )
        )

    # Step 5: Detect Spurious Correlations (high correlation but no causal path)
    spurious_pairs: List[SpuriousPair] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r_ab = correlation_matrix[a][b]
            if abs(r_ab) < 0.38:
                continue
            a_to_b = nx.has_path(G, a, b)
            b_to_a = nx.has_path(G, b, a)
            if not a_to_b and not b_to_a:
                anc_a = nx.ancestors(G, a)
                anc_b = nx.ancestors(G, b)
                common = sorted(anc_a & anc_b)
                conf_txt = ", ".join(common) if common else "shared upstream regime"
                spurious_pairs.append(
                    SpuriousPair(
                        var_a=a,
                        var_b=b,
                        pearson_corr=round(r_ab, 4),
                        direct_causal_effect=0.0,
                        confounders=common,
                        explanation=(
                            f"'{a}' and '{b}' show strong correlation (r={r_ab:+.2f}), "
                            f"but no directed causal path exists between them; association is induced by common driver(s): {conf_txt}."
                        ),
                    )
                )

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return CausalGraphResult(
        nodes=names,
        edges=causal_edges,
        correlation_matrix=correlation_matrix,
        spurious_pairs=spurious_pairs,
        discovery_runtime_ms=runtime_ms,
        model_selection_summary={},
    )
