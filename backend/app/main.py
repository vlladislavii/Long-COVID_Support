from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.routers import patients, measurements, crash_reports, predictions, auth, anomalies
from app.notifier import notifier

app = FastAPI(
    title="Long-COVID Digital Phenotyping API",
    description=(
        "Research and decision-support tool for forecasting Post-Exertional Malaise "
        "in Long COVID patients. Not an autonomous diagnostic system."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(patients.router)
app.include_router(measurements.router)
app.include_router(crash_reports.router)
app.include_router(predictions.router)
app.include_router(anomalies.router)


@app.get("/health", tags=["meta"])
async def health():
    return {"status": "ok", "service": "long-covid-backend"}

@app.websocket("/ws/{patient_id}")
async def websocket_endpoint(websocket: WebSocket, patient_id: str):
    await notifier.connect(websocket, patient_id)
    try:
        while True:
            # Keep the connection open and wait for client to disconnect
            await websocket.receive_text()
    except WebSocketDisconnect:
        notifier.disconnect(websocket, patient_id)
