"""FastAPI application: recognition, shared boards, and the built frontend."""

import io
import json
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi import Path as PathParam
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from backend.app import rooms as board
from backend.app.inference import Recognizer
from backend.app.schemas import (
    Health,
    Metadata,
    Mode,
    ModelName,
    Prediction,
    Recording,
    Room,
    StrokesRequest,
)
from src.data.preprocess import CLASSES, SIZE, BlankImageError, ink_from_image, render_strokes

ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD = 5 * 1024 * 1024
MAX_PIXELS = 25_000_000

# Windows can register wrong types for these, and browsers then refuse the files.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recognizer = Recognizer(ROOT / "models")
    app.state.rooms = board.Rooms()
    yield


app = FastAPI(
    title="Air Whiteboard API",
    version="1.0.0",
    description="Recognises characters written in the air and shares a live whiteboard.",
    lifespan=lifespan,
)


def ready(request: Request, model: str | None = None) -> Recognizer:
    recognizer = request.app.state.recognizer
    if not recognizer.sessions or (model and model not in recognizer.sessions):
        raise HTTPException(503, "The model is not loaded")
    return recognizer


def read_ink(file: UploadFile):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The image is larger than 5 MB")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "The image has too many pixels")
        image.load()
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(400, "The file is not a valid image") from error
    try:
        return ink_from_image(image)
    except BlankImageError as error:
        raise HTTPException(400, str(error)) from error


@app.get("/health", tags=["service"])
async def health(request: Request) -> Health:
    """Server state, GPU presence and loaded models."""
    loaded = list(request.app.state.recognizer.sessions)
    return Health(
        status="ok" if loaded else "loading",
        gpu="CUDAExecutionProvider" in ort.get_available_providers(),
        models=loaded,
        version=app.version,
    )


@app.get("/model/metadata", tags=["service"])
async def metadata(request: Request) -> Metadata:
    """Architecture, classes and measured quality of each model."""
    recognizer = ready(request)
    return Metadata(
        classes=list(CLASSES),
        input_size=SIZE,
        default=recognizer.default,
        models=recognizer.metadata.get("models", []),
    )


# Image work is CPU-bound: plain `def` routes run in FastAPI's thread pool, so
# they do not block the WebSockets.
@app.post("/predict", tags=["recognition"])
def predict(
    request: Request, file: UploadFile, mode: Mode = "auto", model: ModelName | None = None
) -> Prediction:
    """Recognise one character in a picture."""
    recognizer = ready(request, model)
    try:
        return recognizer.predict(read_ink(file), mode, model)
    except BlankImageError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/predict/strokes", tags=["recognition"])
def predict_strokes(request: Request, body: StrokesRequest) -> Prediction:
    """Recognise one character from the path of the finger."""
    return ready(request, body.model).predict(render_strokes(body.strokes), body.mode, body.model)


@app.post(
    "/predict/visualize",
    tags=["recognition"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def visualize(
    request: Request, file: UploadFile, mode: Mode = "auto", model: ModelName | None = None
) -> Response:
    """PNG showing where the model looked (ViT: attention, CNN: activation map)."""
    recognizer = ready(request, model)
    return Response(recognizer.explain(read_ink(file), mode, model), media_type="image/png")


@app.post("/predict/strokes/visualize", tags=["recognition"], response_class=Response)
def visualize_strokes(request: Request, body: StrokesRequest) -> Response:
    """Same explanation, from the path of the finger."""
    recognizer = ready(request, body.model)
    png = recognizer.explain(render_strokes(body.strokes), body.mode, body.model)
    return Response(png, media_type="image/png")


@app.post("/recordings", status_code=201, tags=["air test set"])
def record(body: Recording) -> dict[str, bool]:
    """Save one air-written character. Off unless AIR_RECORD=1 (local use only)."""
    if os.environ.get("AIR_RECORD") != "1":
        raise HTTPException(403, "Recording is turned off on this server")
    folder = Path(os.environ.get("AIR_FOLDER", ROOT / "data/air"))
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{body.writer}.jsonl", "a", encoding="utf-8") as out:
        out.write(json.dumps(body.model_dump()) + "\n")
    return {"saved": True}


@app.post("/rooms", status_code=201, tags=["board"])
async def create_room(request: Request) -> Room:
    """Open a new shared board."""
    return Room(id=request.app.state.rooms.create())


@app.websocket("/ws/rooms/{room_id}")
async def join(socket: WebSocket, room_id: Annotated[str, PathParam(pattern=r"^[\w-]{8,40}$")]):
    await socket.accept()
    room = socket.app.state.rooms.get(room_id)
    if room is None or len(room.clients) >= board.MAX_CLIENTS:
        await socket.close(1013, "The board is full")
        return
    room.clients.add(socket)
    await socket.send_json({"type": "state", "items": [i.model_dump() for i in room.items.values()]})
    await room.announce()
    try:
        while True:
            text = await socket.receive_text()
            if len(text) > board.MAX_MESSAGE:
                await socket.close(1009, "Message too large")
                break
            try:
                message = board.Message.validate_json(text)
            except ValidationError:
                await socket.send_json({"type": "error", "message": "Invalid message"})
                continue
            if room.apply(message):
                await room.send(message.model_dump(), skip=socket)
            else:
                await socket.send_json({"type": "error", "message": "The board is full"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        room.clients.discard(socket)
        await room.announce()


if (ROOT / "frontend/dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="frontend")
