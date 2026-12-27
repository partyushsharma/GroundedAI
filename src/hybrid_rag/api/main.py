"""Local read-only question answering API."""
import hashlib
from datetime import date
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1200)
    as_of: date | None = None


def create_app(engine, data=Path("window/data")):
    app = FastAPI(title="GroundedAI", version="1.0")
    lock = Lock()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return Path(__file__).with_name("index.html").read_text()

    @app.get("/health")
    def health():
        manifest = engine.search.manifest
        return dict(status="ready", passages=manifest["count"], documents=len(manifest["sources"]),
                    dated=any(r["meta"].get("issue_date") for r in engine.search.rows),
                    generation="model" if engine.models else "extractive")

    @app.get("/sources/{chunk_id}")
    def source(chunk_id: int):
        # Serving a PDF reveals every page. Public sources only, pinned to indexed bytes.
        from hybrid_rag.retrieve.search import allowed
        rows = engine.search.rows
        row = next((r for r in rows if r["id"] == chunk_id), None)
        if row is None:
            raise HTTPException(404)
        name = row["meta"]["pdf_name"]
        if Path(name).name != name or any(
                not allowed(r["meta"]) for r in rows if r["meta"]["pdf_name"] == name):
            raise HTTPException(404)
        path = data / "raw" / name
        if not path.is_file():
            raise HTTPException(404)
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != engine.search.manifest["sources"].get(name):
            raise HTTPException(409, "Source changed. Rebuild the index.")
        return Response(content, media_type="application/pdf",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    @app.post("/ask")
    def ask(body: Question):
        with lock:
            return engine.ask(body.question, body.as_of)

    return app
