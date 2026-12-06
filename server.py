"""
server.py: web backend. Serves web/ and one endpoint.

    pip install fastapi uvicorn python-multipart opencv-python
    uvicorn server:app --port 8000          # then open http://localhost:8000

POST /api/fly   form fields: image (file), n (50..200), controller ("qmix" | "orca"), depth (0..0.4)
GET  /api/status  which checkpoints are loaded
"""
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

import pipeline

ENCODER = os.environ.get("ENCODER_CKPT", "runs/encoder/best.pt")
QMIX = os.environ.get("QMIX_CKPT", "runs/qmix_orca_long/final.pt")
MAX_BYTES = 8 * 1024 * 1024

app = FastAPI(title="Drone Light Show")
models = pipeline.Models(ENCODER, QMIX)


@app.get("/api/status")
def status():
    return models.status()


@app.post("/api/fly")
def fly(image: UploadFile = File(...), n: int = Form(100), controller: str = Form("orca"), depth: float = Form(0.12),
        source: str = Form("mask"), fill: bool = Form(False)):
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 8 MB.")
    if not 50 <= n <= 200:
        raise HTTPException(400, "n must be between 50 and 200.")
    if controller not in ("qmix", "orca"):
        raise HTTPException(400, "controller must be 'qmix' or 'orca'.")
    try:
        return pipeline.fly_image(models, data, n=n, controller=controller, depth=min(max(depth, 0.0), 0.4),
                                  source=source if source in ("mask", "encoder") else "mask", fill=fill)
    except ValueError as e:
        raise HTTPException(400, str(e))


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"), html=True), name="web")