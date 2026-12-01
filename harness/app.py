"""FastAPI application exposing the harness control plane and dashboard (FR-5.2 API)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from harness.audit import AuditLog, RotatingJSONLWriter
from harness.engine import RUNNING, SessionEngine, SessionError
from harness.models import ModelError, list_artifacts, load_model
from harness.settings import CompatibilityError, RuntimeConfig, check_topology, load_runtime
from shn.config import load_topology, load_training, topology_fingerprint

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class StartModelRequest(BaseModel):
    path: str | None = None
    acknowledge_topology: bool = False


class ModeRequest(BaseModel):
    mode: str


class FailureRequest(BaseModel):
    link: list[str] | None = None
    onset_s: float | None = None


class RerouteRequest(BaseModel):
    demand_index: int
    path_index: int
    force: bool = False


class RollbackRequest(BaseModel):
    count: int = 1


class ProtectedRequest(BaseModel):
    switches: list[str] = []
    links: list[list[str]] = []


class HarnessContext:
    """Holds the single active session and model; the demo is single-user."""

    def __init__(self, runtime_config: RuntimeConfig) -> None:
        self.runtime_config = runtime_config
        self.topology = load_topology()
        self.training = load_training()
        diagnostics = check_topology(self.topology, self.training)
        if diagnostics:
            raise CompatibilityError("; ".join(diagnostics))
        self.fingerprint = topology_fingerprint(self.topology)
        self.model = None
        self.password = os.environ.get(self.training["odl"]["password_env"], "")
        self.session_id = "s-" + __import__("datetime").datetime.now().strftime("%Y%m%d-%H%M%S")
        writer = RotatingJSONLWriter(
            runtime_config.log_dir / f"{self.session_id}.jsonl",
            runtime_config.log_max_bytes,
            runtime_config.log_backup_count,
        )
        self.audit = AuditLog(writer, self.session_id)
        self.engine: SessionEngine | None = None
        self._build_engine()

    def _provenance(self) -> dict:
        recorded = None
        if self.model is not None:
            sidecar = self.model.path.parent / "topology.sha256"
            if sidecar.exists():
                recorded = sidecar.read_text(encoding="utf-8").strip()
        return {
            "topology_fingerprint": self.fingerprint,
            "recorded_fingerprint": recorded,
            "model_path": str(self.model.path) if self.model is not None else None,
            "verified": self.model is not None and recorded == self.fingerprint,
        }

    def _build_engine(self) -> None:
        from harness.runtime import MininetRuntime

        runtime = MininetRuntime(self.topology, self.training, self.password)
        self.engine = SessionEngine(
            self.topology,
            self.training,
            self.runtime_config,
            runtime,
            self.audit,
            model_provider=lambda: self.model,
            model_provenance=self._provenance(),
        )

    def load_model(self, path: str) -> dict:
        model = load_model(path, self.topology, self.training)
        self.model = model
        if self.engine is not None:
            self.engine.model_provenance = self._provenance()
        self.audit.log(
            "MODEL_LOADED",
            mode=self.engine.mode if self.engine else None,
            model=str(model.path),
            algorithm=model.algorithm,
            n_actions=model.n_actions,
        )
        return {
            "path": str(model.path),
            "algorithm": model.algorithm,
            "n_actions": model.n_actions,
            "observation_shape": list(model.observation_shape) if model.observation_shape else None,
        }

    def unload_model(self) -> None:
        if self.engine is not None and self.engine.state == RUNNING:
            self.engine.pause_agent()
        path = str(self.model.path) if self.model is not None else None
        self.model = None
        self.audit.log("MODEL_UNLOADED", model=path)

    def engine_or_error(self) -> SessionEngine:
        if self.engine is None:
            raise HTTPException(status_code=409, detail="engine is not initialised")
        return self.engine


def create_app(runtime_config: RuntimeConfig | None = None) -> FastAPI:
    config = runtime_config or load_runtime()
    context = HarnessContext(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            # Ctrl-C / uvicorn shutdown must tear down Mininet, clients, and links
            # even when the Agent is mid-run; otherwise stale OVS state lingers.
            engine = context.engine
            if engine is not None:
                try:
                    engine.shutdown()
                except Exception:  # noqa: BLE001 - best-effort shutdown
                    pass

    app = FastAPI(title="Self-Healing Network Harness", version="2.0", lifespan=lifespan)
    app.state.context = context

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        page = WEB_DIR / "index.html"
        if page.exists():
            return HTMLResponse(page.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Self-Healing Network Harness</h1><p>web/index.html missing</p>")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "session_id": context.session_id}

    @app.get("/api/state")
    def state() -> dict:
        engine = context.engine_or_error()
        return engine.snapshot()

    @app.get("/api/topology")
    def topology() -> dict:
        engine = context.engine_or_error()
        snapshot = engine.snapshot()
        return {"links": snapshot["links"], "switches": context.topology["switches"], "hosts": context.topology["hosts"], "demands": context.topology["demands"]}

    @app.get("/api/models")
    def models() -> dict:
        return {
            "available": list_artifacts(),
            "loaded": (
                {"path": str(context.model.path), "algorithm": context.model.algorithm}
                if context.model is not None
                else None
            ),
            "allow_upload": config.allow_upload,
            "default": config.default_model,
        }

    @app.post("/api/models/load")
    def load(req: StartModelRequest) -> dict:
        path = req.path or config.default_model
        try:
            return context.load_model(path)
        except ModelError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/models/unload")
    def unload() -> dict:
        context.unload_model()
        return {"unloaded": True}

    @app.post("/api/session/start")
    def session_start() -> dict:
        engine = context.engine_or_error()
        try:
            engine.start_session()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return engine.snapshot()

    @app.post("/api/session/reset")
    def session_reset() -> dict:
        engine = context.engine_or_error()
        try:
            engine.reset_session()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return engine.snapshot()

    @app.post("/api/agent/start")
    def agent_start(req: StartModelRequest) -> dict:
        engine = context.engine_or_error()
        try:
            engine.start_agent(acknowledge_topology=req.acknowledge_topology)
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return engine.snapshot()

    @app.post("/api/agent/pause")
    def agent_pause() -> dict:
        engine = context.engine_or_error()
        try:
            engine.pause_agent()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return engine.snapshot()

    @app.post("/api/agent/kill")
    def agent_kill() -> dict:
        engine = context.engine_or_error()
        engine.kill_switch()
        return engine.snapshot()

    @app.post("/api/agent/mode")
    def agent_mode(req: ModeRequest) -> dict:
        engine = context.engine_or_error()
        try:
            engine.set_mode(req.mode)
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return engine.snapshot()

    @app.post("/api/agent/approve")
    def agent_approve() -> dict:
        engine = context.engine_or_error()
        try:
            engine.approve()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"approved": True}

    @app.post("/api/agent/reject")
    def agent_reject() -> dict:
        engine = context.engine_or_error()
        try:
            engine.reject()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"rejected": True}

    @app.post("/api/failures/inject")
    def failure_inject(req: FailureRequest) -> dict:
        engine = context.engine_or_error()
        try:
            return engine.inject_failure(req.link, req.onset_s)
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/failures/restore")
    def failure_restore() -> dict:
        engine = context.engine_or_error()
        try:
            return engine.restore_failure()
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/manual/reroute")
    def manual_reroute(req: RerouteRequest) -> dict:
        engine = context.engine_or_error()
        try:
            return engine.manual_reroute(req.demand_index, req.path_index, force=req.force)
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/rollback")
    def rollback(req: RollbackRequest) -> dict:
        engine = context.engine_or_error()
        try:
            return {"results": engine.rollback_last(req.count)}
        except SessionError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/guardrails/protect")
    def protect(req: ProtectedRequest) -> dict:
        engine = context.engine_or_error()
        engine.guardrails.set_protected(req.switches, req.links)
        context.audit.log(
            "GUARDRAILS_UPDATED",
            mode=engine.mode,
            protected_switches=engine.guardrails.protected_switches,
            protected_links=engine.guardrails.protected_links,
        )
        snapshot = engine.snapshot()
        return snapshot["guardrails"]

    @app.get("/api/logs")
    def logs(
        event: str | None = None,
        guardrail: str | None = None,
        execution: str | None = None,
        demand: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 200,
    ) -> dict:
        records = context.audit.filter(
            event=event,
            guardrail=guardrail,
            execution=execution,
            demand=demand,
            since=since,
            until=until,
            limit=limit,
        )
        return {"count": len(records), "records": records}

    @app.get("/api/logs/export")
    def logs_export(
        format: str = "json",
        event: str | None = None,
        guardrail: str | None = None,
        execution: str | None = None,
        demand: str | None = None,
    ):
        records = context.audit.filter(
            event=event, guardrail=guardrail, execution=execution, demand=demand, limit=None
        )
        try:
            body = context.audit.export(format, records)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        media = "text/csv" if format.lower() == "csv" else "application/json"
        filename = f"{context.session_id}_audit.{ 'csv' if format.lower() == 'csv' else 'json'}"
        return Response(content=body, media_type=media, headers={"Content-Disposition": f"attachment; filename={filename}"})

    return app


def get_app() -> FastAPI:  # convenience for ``uvicorn harness.app:get_app --factory``
    return create_app()