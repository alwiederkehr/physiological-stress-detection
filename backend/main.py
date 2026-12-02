"""Local FastAPI entry point. Run from the repository root."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
from fastapi import FastAPI, HTTPException
from backend.schemas import Measurement
from backend.model_service import ModelService
from backend.monitoring_service import MonitoringService
from backend.fhir_service import observation

ROOT = Path(__file__).resolve().parents[1]

def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        path = model_path or os.environ.get('STRESS_MODEL_PATH') or ROOT / 'model/stress_pipeline.joblib'
        app.state.monitor = MonitoringService(ModelService(path))
        yield
    app = FastAPI(title='Physiological Stress Monitoring', version='1.0', lifespan=lifespan)

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_loaded': True}

    @app.post('/measurements')
    def measurements(measurement: Measurement):
        try:
            return app.state.monitor.receive(measurement.model_dump())
        except ValueError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @app.get('/status')
    def status():
        return app.state.monitor.status()

    @app.get('/history')
    def history():
        return app.state.monitor.history()

    @app.post('/reset')
    def reset():
        app.state.monitor.reset()
        return {'status': 'reset'}

    @app.get('/fhir/latest')
    def fhir_latest():
        p = app.state.monitor.status()['latest_prediction']
        if p is None:
            raise HTTPException(404, detail='No completed prediction available')
        return observation(p)
    return app

app = create_app()
