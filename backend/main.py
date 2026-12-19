from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import os
from .replay import Replay, ROOT


class Selection(BaseModel):
    id: str


def create_app(folder: Path | None = None):
    @asynccontextmanager
    async def lifespan(app):
        source = ROOT / "artifacts"
        if not (source / "models/best.keras").exists():
            source = ROOT / "data/processed"
        if folder is None and os.getenv("WISENSE_VERSION") == "3":
            source = ROOT / "data/processed/v3"
            if not (source / "models/best.keras").exists():
                raise FileNotFoundError("Run python -m scripts.import_v3 <export.zip>")
        app.state.engine = Replay(folder or source)
        yield

    app = FastAPI(title="WiSense", lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request):
        engine = request.app.state.engine
        band = engine.config["wifi_band"]
        return {"model": engine.metrics["best"] if engine.metrics else None,
                "samples": len(engine.records), "environment": engine.config["environment"],
                "band": " / ".join(band) if isinstance(band, list) else band, "duration_ms": engine.config["seconds"] * 1000}

    @app.get("/api/samples")
    def samples(request: Request):
        return list(request.app.state.engine.records.values())

    @app.get("/api/replay/{sample_id}")
    def replay(sample_id: str, request: Request):
        engine = request.app.state.engine
        if sample_id not in engine.records:
            raise HTTPException(404, "Kayıt bulunamadı")
        return engine.frame(sample_id)

    @app.post("/api/predict")
    def predict(selection: Selection, request: Request):
        if not request.app.state.engine.predictor:
            raise HTTPException(503, "Colab model paketi henüz yüklenmedi")
        return replay(selection.id, request)

    @app.get("/api/metrics")
    def metrics(request: Request):
        return request.app.state.engine.metrics or {"best": None, "models": {}}

    dist = ROOT / "frontend/dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app


app = create_app()
