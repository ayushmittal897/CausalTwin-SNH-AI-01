"""Unified dataset loader and custom CSV parser for CausalTwin."""

from __future__ import annotations

import io
from typing import Dict, List, Optional
import pandas as pd

from causal_twin.schemas import DatasetBundle, VariableSpec
from .real_data import load_uci_energy_dataset
from .synthetic import generate_cloud_cascade, generate_smart_manufacturing


SCENARIO_CATALOG = [
    {
        "scenario_id": "cloud_cascade",
        "name": "Cloud Microservice Latency Cascade",
        "domain": "Cloud AIOps / SRE",
        "origin": "synthetic_ground_truth",
    },
    {
        "scenario_id": "smart_manufacturing",
        "name": "Industrial Thermal-Vibration Bearing Twin",
        "domain": "Smart Manufacturing / Predictive Maintenance",
        "origin": "synthetic_ground_truth",
    },
    {
        "scenario_id": "uci_building_energy",
        "name": "UCI Smart Building Energy Telemetry (Real Dataset)",
        "domain": "Smart Energy / Building Operations",
        "origin": "real_public_dataset",
    },
]


def list_available_scenarios() -> List[Dict[str, str]]:
    return list(SCENARIO_CATALOG)


def get_dataset_bundle(scenario_id: str) -> DatasetBundle:
    if scenario_id == "cloud_cascade":
        return generate_cloud_cascade()
    if scenario_id == "smart_manufacturing":
        return generate_smart_manufacturing()
    if scenario_id == "uci_building_energy":
        return load_uci_energy_dataset()
    raise KeyError(f"Unknown scenario_id: {scenario_id}")


def parse_custom_csv(
    csv_bytes: bytes,
    scenario_id: str,
    name: str,
    target_variable: str,
    target_threshold: float,
    target_direction: str = "below",
    non_actionable_vars: Optional[List[str]] = None,
) -> DatasetBundle:
    """Validate and ingest a user-uploaded multivariate time-series CSV."""
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if df.shape[0] < 30:
        raise ValueError("Custom CSV must contain at least 30 time-series rows for causal discovery.")

    timestamp_col = None
    for candidate in ["timestamp", "date", "time", "datetime"]:
        if candidate in df.columns:
            timestamp_col = candidate
            break

    if timestamp_col:
        timestamps = df[timestamp_col].astype(str).tolist()
        numeric_df = df.drop(columns=[timestamp_col])
    else:
        timestamps = [f"t+{i}" for i in range(len(df))]
        numeric_df = df

    numeric_df = numeric_df.select_dtypes(include=["number"]).dropna()
    if numeric_df.shape[1] < 3:
        raise ValueError("Custom CSV must contain at least 3 numeric columns.")
    if target_variable not in numeric_df.columns:
        raise ValueError(f"Target variable '{target_variable}' not found among numeric columns: {list(numeric_df.columns)}")

    timestamps = timestamps[: len(numeric_df)]
    non_act = set(non_actionable_vars or []) | {target_variable}
    variables = []
    for col in numeric_df.columns:
        vmin = float(numeric_df[col].min())
        vmax = float(numeric_df[col].max())
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        variables.append(
            VariableSpec(
                name=col,
                label=col.replace("_", " ").title(),
                unit="",
                actionable=(col not in non_act),
                min_val=vmin,
                max_val=vmax,
                intervention_cost=1.0,
                description="User-uploaded telemetry stream.",
            )
        )

    records = [{col: float(row[col]) for col in numeric_df.columns} for _, row in numeric_df.iterrows()]
    return DatasetBundle(
        scenario_id=scenario_id,
        name=name,
        domain="Custom Uploaded System",
        description=f"User-uploaded dataset ({len(records)} steps, {len(variables)} variables).",
        origin="custom_upload",
        source_citation="User-provided CSV upload",
        target_variable=target_variable,
        target_threshold=target_threshold,
        target_direction="above" if target_direction == "above" else "below",
        timestamps=timestamps,
        records=records,
        events=[],
        variables=variables,
        ground_truth_edges=None,
    )
