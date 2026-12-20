from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["CIOV RAG Chatbot API"])
    model: str = Field(..., examples=["gemini-3.5-flash-lite"])


class IngestResponse(BaseModel):
    documents_loaded: int = Field(..., examples=[5])
    chunks_indexed: int = Field(..., examples=[24])
    sources: list[str] = Field(
        ...,
        examples=[["consultas_e_agendamento.md", "tratamentos.md"]],
    )
    collection_name: str = Field(..., examples=["ciov_docs"])


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Pergunta do paciente ou familiar sobre o CIOV.",
        examples=["Quais convênios o CIOV aceita e qual o valor da primeira consulta particular?"],
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    chunks_used: int
