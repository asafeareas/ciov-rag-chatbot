from fastapi import FastAPI, HTTPException, status

from app.config import get_settings
from app.ingest import ingest_documents
from app.rag import ask_question
from app.schemas import AskRequest, AskResponse, HealthResponse, IngestResponse

app = FastAPI(
    title="CIOV RAG Chatbot API",
    description=(
        "Assistente inteligente baseado em RAG (FastAPI + LangChain + ChromaDB + Gemini) "
        "para o Centro Integrado de Oncologia Vitalis (CIOV)."
    ),
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
def health_check() -> HealthResponse:
    """Verifica se a API está online e retorna o modelo configurado."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="CIOV RAG Chatbot API",
        model=settings.gemini_model,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Base de Conhecimento"])
def ingest_endpoint() -> IngestResponse:
    """Carrega os documentos da pasta docs/, gera embeddings e indexa no ChromaDB."""
    try:
        result = ingest_documents()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return IngestResponse(**result)


@app.post("/ask", response_model=AskResponse, tags=["Assistente RAG"])
def ask_endpoint(payload: AskRequest) -> AskResponse:
    """Responde perguntas com base exclusivamente nos documentos institucionais do CIOV."""
    try:
        result = ask_question(payload.question)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return AskResponse(**result)
