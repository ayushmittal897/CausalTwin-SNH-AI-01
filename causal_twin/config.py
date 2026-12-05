"""Central configuration and metadata for CausalTwin."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class EngineConfig(BaseModel):
    max_lag: int = 2
    alpha_partial_corr: float = 0.05
    lasso_alpha: float = 0.04
    min_edge_strength: float = 0.075
    n_bootstrap: int = 16
    bootstrap_threshold: float = 0.50
    confidence_level: float = 0.80
    random_seed: int = 42
    forecast_horizon: int = 18


DEFAULT_ENGINE_CONFIG = EngineConfig()
