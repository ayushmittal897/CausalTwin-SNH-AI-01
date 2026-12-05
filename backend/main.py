"""FastAPI entrypoint for CausalTwin backend and static dashboard serving."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from causal_twin import __version__
from causal_twin.config import PROJECT_ROOT
from causal_twin.engine.simulator import _default_anchor_step
from causal_twin.schemas import OptimizeInterventionRequest, SimulationRequest
from .service import service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(
    title="CausalTwin AI API",
    description="Temporal Structural Causal Discovery, Counterfactual Do-Calculus Simulator, and Minimal Intervention Engine.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "CausalTwin",
        "version": __version__,
        "scenarios": service.list_scenarios(),
    }


@app.get("/api/scenarios")
def get_scenarios() -> Dict[str, Any]:
    return {"scenarios": service.list_scenarios()}


@app.get("/api/scenarios/{scenario_id}")
def get_scenario_detail(scenario_id: str) -> Dict[str, Any]:
    try:
        ctx = service.get_or_build(scenario_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load scenario: {exc}") from exc

    anchor = _default_anchor_step(ctx.bundle)
    root_causes = service.root_causes(scenario_id, anchor_step=anchor)
    return {
        "bundle": ctx.bundle.model_dump(),
        "graph": ctx.graph.model_dump(),
        "default_anchor_step": anchor,
        "root_causes": root_causes.model_dump(),
    }


@app.get("/api/scenarios/{scenario_id}/graph")
def get_graph(scenario_id: str) -> Dict[str, Any]:
    try:
        ctx = service.get_or_build(scenario_id)
        return ctx.graph.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/scenarios/{scenario_id}/root-causes")
def get_root_causes(scenario_id: str, anchor_step: Optional[int] = None) -> Dict[str, Any]:
    try:
        return service.root_causes(scenario_id, anchor_step=anchor_step).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/simulate")
def run_simulation(req: SimulationRequest) -> Dict[str, Any]:
    try:
        return service.simulate(req).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/optimize")
def run_optimization(req: OptimizeInterventionRequest) -> Dict[str, Any]:
    try:
        return service.optimize(req).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
    name: str = Form("Custom System Dataset"),
    target_variable: str = Form(...),
    target_threshold: float = Form(...),
    target_direction: str = Form("below"),
    non_actionable: str = Form(""),
) -> Dict[str, Any]:
    try:
        raw = await file.read()
        non_act_list = [x.strip() for x in non_actionable.split(",") if x.strip()]
        ctx = service.register_custom_csv(
            csv_bytes=raw,
            name=name,
            target_variable=target_variable,
            target_threshold=target_threshold,
            target_direction=target_direction,
            non_actionable_vars=non_act_list,
        )
        anchor = _default_anchor_step(ctx.bundle)
        return {
            "scenario_id": ctx.bundle.scenario_id,
            "bundle": ctx.bundle.model_dump(),
            "graph": ctx.graph.model_dump(),
            "default_anchor_step": anchor,
            "root_causes": service.root_causes(ctx.bundle.scenario_id, anchor_step=anchor).model_dump(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV ingestion failed: {exc}") from exc


@app.get("/api/benchmarks")
def get_benchmarks(refresh: bool = False) -> Dict[str, Any]:
    return service.get_benchmarks(refresh=refresh)


@app.get("/api/logs")
def get_logs() -> Dict[str, List[Dict[str, str]]]:
    return {"logs": service.get_logs()}


# Serve built frontend in production/cloud mode
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
