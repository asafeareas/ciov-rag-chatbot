from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.config import Settings
from app.ingest import ingest_documents
from app.rag import ask_question
from tests.test_ingest import FakeEmbeddings


def test_ask_question_returns_answer_and_sources(tmp_path: Path) -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    settings = Settings(
        google_api_key="test-key",
        docs_dir=str(docs_dir),
        chroma_persist_dir=str(tmp_path / "chroma_rag"),
        chroma_collection_name="ciov_rag_test",
        retrieval_top_k=3,
    )
    fake_embeddings = FakeEmbeddings()
    ingest_documents(settings=settings, embeddings=fake_embeddings)

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="O CIOV oferece quimioterapia ambulatorial, imunoterapia e terapia-alvo."
                )
            ]
        )
    )

    result = ask_question(
        question="Quais tratamentos de quimioterapia o CIOV oferece?",
        settings=settings,
        embeddings=fake_embeddings,
        llm=fake_llm,
    )

    assert "quimioterapia" in result["answer"].lower()
    assert result["chunks_used"] == 3
    assert len(result["sources"]) >= 1
    assert all(src.endswith(".md") for src in result["sources"])


def test_ask_question_raises_when_vectorstore_is_empty(tmp_path: Path) -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    settings = Settings(
        google_api_key="test-key",
        docs_dir=str(docs_dir),
        chroma_persist_dir=str(tmp_path / "chroma_empty"),
        chroma_collection_name="ciov_empty_test",
    )

    with pytest.raises(RuntimeError, match="base vetorial está vazia"):
        ask_question(
            question="Qual o horário de funcionamento?",
            settings=settings,
            embeddings=FakeEmbeddings(),
            llm=GenericFakeChatModel(messages=iter([AIMessage(content="ok")])),
        )
