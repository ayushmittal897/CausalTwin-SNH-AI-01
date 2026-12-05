"""Real-world public dataset integration: UCI Appliances Energy Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd

from causal_twin.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from causal_twin.schemas import DatasetBundle, EventRecord, VariableSpec


def load_uci_energy_dataset() -> DatasetBundle:
    """Load preprocessed UCI Appliances Energy Prediction window (10-min telemetry)."""
    processed_path = PROCESSED_DATA_DIR / "uci_energy_window.csv"
    raw_path = RAW_DATA_DIR / "energydata_complete.csv"

    if processed_path.exists():
        df = pd.read_csv(processed_path)
    elif raw_path.exists():
        full_df = pd.read_csv(raw_path)
        cols = ["date", "T_out", "RH_out", "Windspeed", "Press_mm_hg", "T1", "RH_1", "lights", "Appliances"]
        df = full_df[cols].iloc[200:1160].copy().reset_index(drop=True)
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
    else:
        raise FileNotFoundError(
            "Real dataset not found. Run `python scripts/download_real_dataset.py` to fetch UCI Appliances Energy data."
        )

    timestamps = df["date"].astype(str).tolist()
    feature_cols = ["T_out", "RH_out", "Windspeed", "Press_mm_hg", "T1", "RH_1", "lights", "Appliances"]
    records: List[Dict[str, float]] = [
        {col: float(row[col]) for col in feature_cols} for _, row in df.iterrows()
    ]

    events: List[EventRecord] = []
    for idx, rec in enumerate(records):
        if rec["Appliances"] >= 250.0 and (not events or idx - events[-1].step >= 12):
            events.append(
                EventRecord(
                    step=idx,
                    timestamp=timestamps[idx],
                    event_type="peak_demand_spike",
                    variable="Appliances",
                    magnitude=rec["Appliances"],
                    description=f"Observed real peak appliance load ({rec['Appliances']:.0f} Wh).",
                )
            )
            if len(events) >= 5:
                break

    variables = [
        VariableSpec(
            name="T_out",
            label="Outdoor Temperature",
            unit="°C",
            actionable=False,
            min_val=float(df["T_out"].min()),
            max_val=float(df["T_out"].max()),
            intervention_cost=10.0,
            description="Weather station outdoor ambient temperature (non-actionable).",
        ),
        VariableSpec(
            name="RH_out",
            label="Outdoor Humidity",
            unit="%",
            actionable=False,
            min_val=float(df["RH_out"].min()),
            max_val=float(df["RH_out"].max()),
            intervention_cost=10.0,
            description="Outdoor relative humidity (non-actionable weather variable).",
        ),
        VariableSpec(
            name="Windspeed",
            label="Outdoor Windspeed",
            unit="m/s",
            actionable=False,
            min_val=float(df["Windspeed"].min()),
            max_val=float(df["Windspeed"].max()),
            intervention_cost=10.0,
            description="Local weather windspeed (non-actionable).",
        ),
        VariableSpec(
            name="Press_mm_hg",
            label="Barometric Pressure",
            unit="mmHg",
            actionable=False,
            min_val=float(df["Press_mm_hg"].min()),
            max_val=float(df["Press_mm_hg"].max()),
            intervention_cost=10.0,
            description="Local atmospheric pressure from weather station (non-actionable).",
        ),
        VariableSpec(
            name="T1",
            label="Kitchen Zone Temp",
            unit="°C",
            actionable=True,
            min_val=float(df["T1"].min()),
            max_val=float(df["T1"].max()),
            intervention_cost=1.2,
            description="Actionable indoor kitchen zone thermostat temperature.",
        ),
        VariableSpec(
            name="RH_1",
            label="Indoor Kitchen Humidity",
            unit="%",
            actionable=True,
            min_val=float(df["RH_1"].min()),
            max_val=float(df["RH_1"].max()),
            intervention_cost=0.9,
            description="Actionable indoor ventilation / dehumidification level.",
        ),
        VariableSpec(
            name="lights",
            label="Lighting Fixture Load",
            unit="Wh",
            actionable=True,
            min_val=float(df["lights"].min()),
            max_val=float(df["lights"].max()),
            intervention_cost=0.6,
            description="Actionable indoor lighting energy consumption.",
        ),
        VariableSpec(
            name="Appliances",
            label="Total Appliance Energy",
            unit="Wh",
            actionable=False,
            min_val=float(df["Appliances"].min()),
            max_val=float(df["Appliances"].max()),
            intervention_cost=10.0,
            description="Target building energy consumption per 10-min interval (target <= 110 Wh).",
        ),
    ]

    return DatasetBundle(
        scenario_id="uci_building_energy",
        name="UCI Smart Building Energy Telemetry (Real Dataset)",
        domain="Smart Energy / Building Operations",
        description=(
            "Real 10-minute wireless sensor network telemetry from a low-energy building (Candanedo et al., UCI ML Repository). "
            "Separates exogenous weather drivers from actionable indoor HVAC/lighting controls to curb peak energy load."
        ),
        origin="real_public_dataset",
        source_citation="UCI Machine Learning Repository: Appliances Energy Prediction (ID 374, Candanedo et al., 2017)",
        target_variable="Appliances",
        target_threshold=110.0,
        target_direction="below",
        timestamps=timestamps,
        records=records,
        events=events,
        variables=variables,
        ground_truth_edges=None,
    )
