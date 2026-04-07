import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.config import settings

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from app.vectorstore import load_vectorstore
        load_vectorstore()
    except Exception as exc:
        logger.warning("FAISS index not loaded: %s — run scripts/ingest.py first", exc)
    yield


app = FastAPI(
    title="First500days AI Agent",
    description="RAG-powered AI agent for startup questions using the First500days blog knowledge base.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    source: list[str]


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, tags=["agent"])
def ask(request: AskRequest):
    logger.info("POST /ask | session=%s | query=%r", request.session_id, request.query[:80])
    try:
        result = run_agent(request.query, request.session_id)
        return AskResponse(**result)
    except Exception as exc:
        logger.error("Agent error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Agent encountered an error.")
