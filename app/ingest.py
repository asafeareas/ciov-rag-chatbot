from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings

MARKDOWN_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", " ", ""]


def _extract_document_title(content: str, fallback: str) -> str:
    """Extrai o título principal (# ...) do documento Markdown."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def load_markdown_documents(docs_dir: Path) -> list[Document]:
    """Carrega todos os arquivos Markdown da pasta de documentos do CIOV."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Diretório de documentos não encontrado: {docs_dir}")

    files = sorted(docs_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .md encontrado em: {docs_dir}")

    documents: list[Document] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        title = _extract_document_title(content, file_path.stem)
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "path": f"docs/{file_path.name}",
                    "title": title,
                },
            )
        )
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Divide os documentos em chunks preservando seções Markdown e contexto do título."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=MARKDOWN_SEPARATORS,
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        title = chunk.metadata.get("title")
        if title and not chunk.page_content.lstrip().startswith(f"# {title}"):
            chunk.page_content = f"# {title}\n\n{chunk.page_content.lstrip()}"
    return chunks


def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Instancia o cliente de embeddings do Google Gemini."""
    if not settings.google_api_key or settings.google_api_key == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY não configurada. Defina a chave no arquivo .env antes de executar a ingestão."
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )


def ingest_documents(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> dict[str, Any]:
    """Executa o pipeline completo de ingestão (idempotente) no ChromaDB."""
    cfg = settings or get_settings()
    embedding_fn = embeddings or get_embeddings(cfg)

    documents = load_markdown_documents(cfg.docs_path)
    chunks = split_documents(
        documents,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=cfg.chroma_collection_name,
        embedding_function=embedding_fn,
        persist_directory=str(cfg.chroma_path),
    )

    # Limpa registros anteriores para tornar a reindexação idempotente
    existing_ids = vectorstore.get().get("ids", [])
    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    chunk_ids = [
        f"{chunk.metadata['source']}::{chunk.metadata['chunk_index']}"
        for chunk in chunks
    ]
    vectorstore.add_documents(documents=chunks, ids=chunk_ids)

    return {
        "documents_loaded": len(documents),
        "chunks_indexed": len(chunks),
        "sources": sorted({doc.metadata["source"] for doc in documents}),
        "collection_name": cfg.chroma_collection_name,
    }
