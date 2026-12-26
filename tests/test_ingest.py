from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.ingest import ingest_documents, load_markdown_documents, split_documents


class FakeEmbeddings(Embeddings):
    """Embeddings determinísticos leves para testes locais sem chamada externa."""

    def _embed(self, text: str) -> list[float]:
        # Vetor simples de 8 dimensões baseado em contagem de caracteres
        length = float(len(text))
        return [
            length % 10.0,
            float(text.lower().count("oncologia")),
            float(text.lower().count("quimioterapia")),
            float(text.lower().count("convênio")),
            float(text.lower().count("agendamento")),
            float(text.lower().count("paulista")),
            float(text.lower().count("crm")),
            1.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_load_and_split_ciov_documents() -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    docs = load_markdown_documents(docs_dir)

    assert len(docs) == 5
    sources = {d.metadata["source"] for d in docs}
    assert "tratamentos.md" in sources
    assert "equipe.md" in sources

    chunks = split_documents(docs, chunk_size=1200, chunk_overlap=200)
    assert len(chunks) > len(docs)
    assert all("chunk_index" in c.metadata for c in chunks)
    assert all(c.page_content.startswith("# ") for c in chunks)


def test_ingest_documents_is_idempotent(tmp_path: Path) -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    settings = Settings(
        google_api_key="test-key",
        docs_dir=str(docs_dir),
        chroma_persist_dir=str(tmp_path / "chroma_test"),
        chroma_collection_name="ciov_test",
    )
    fake_embeddings = FakeEmbeddings()

    first_run = ingest_documents(settings=settings, embeddings=fake_embeddings)
    second_run = ingest_documents(settings=settings, embeddings=fake_embeddings)

    assert first_run["documents_loaded"] == 5
    assert first_run["chunks_indexed"] > 5
    assert second_run["chunks_indexed"] == first_run["chunks_indexed"]
    assert len(first_run["sources"]) == 5
