from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "CIOV RAG Chatbot API"
    assert "model" in body


def test_ingest_endpoint_success(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.ingest_documents",
        lambda: {
            "documents_loaded": 5,
            "chunks_indexed": 22,
            "sources": ["tratamentos.md", "equipe.md"],
            "collection_name": "ciov_docs",
        },
    )

    response = client.post("/ingest")
    assert response.status_code == 200
    body = response.json()
    assert body["documents_loaded"] == 5
    assert body["chunks_indexed"] == 22


def test_ask_endpoint_success(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.ask_question",
        lambda question: {
            "question": question,
            "answer": "O CIOV funciona de segunda a sexta, das 07h30 às 19h00.",
            "sources": ["consultas_e_agendamento.md"],
            "chunks_used": 2,
        },
    )

    response = client.post(
        "/ask",
        json={"question": "Qual o horário de funcionamento do CIOV?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "07h30" in body["answer"]
    assert body["sources"] == ["consultas_e_agendamento.md"]
    assert body["chunks_used"] == 2


def test_ask_endpoint_returns_409_when_not_ingested(monkeypatch) -> None:
    def _raise_empty(_question: str):
        raise RuntimeError("A base vetorial está vazia.")

    monkeypatch.setattr("app.main.ask_question", _raise_empty)

    response = client.post("/ask", json={"question": "Quais convênios são aceitos?"})
    assert response.status_code == 409
    assert "vazia" in response.json()["detail"].lower()


def test_ask_endpoint_validates_short_question() -> None:
    response = client.post("/ask", json={"question": "oi"})
    assert response.status_code == 422
