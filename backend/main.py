"""Chat API and static frontend.

Run from the project folder:
    .venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from backend.rag import knowledge_base

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class HistoryTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)
    documents_only: bool = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    import threading

    threading.Thread(target=knowledge_base.warmup, daemon=True).start()
    yield


app = FastAPI(title="RAG Chat", lifespan=lifespan)


@app.get("/api/status")
def status():
    return knowledge_base.status()


@app.post("/api/chat")
def chat(body: ChatRequest):
    history = [turn.model_dump() for turn in body.history]

    def events():
        try:
            yield from knowledge_base.stream_answer(
                body.message.strip(), history, body.documents_only
            )
        except Exception as exc:
            from backend.rag import _sse

            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        iterate_in_threadpool(events()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one file.")
    payload: list[tuple[str, bytes]] = []
    for upload in files:
        name = upload.filename or ""
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"{name or 'A file'} is empty.")
        payload.append((name, data))
    try:
        saved = knowledge_base.save_uploads(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"saved": saved, "status": knowledge_base.status()}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    try:
        knowledge_base.delete_document(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return knowledge_base.status()


@app.post("/api/documents/{name}/summarize")
def summarize_document(name: str):
    try:
        return knowledge_base.summarize(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/index/rebuild")
def rebuild_index():
    try:
        return knowledge_base.rebuild()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")
