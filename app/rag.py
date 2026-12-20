from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings, get_settings
from app.ingest import get_embeddings

SYSTEM_PROMPT = """Você é o assistente virtual oficial do Centro Integrado de Oncologia Vitalis (CIOV).
Responda às dúvidas de pacientes e familiares com clareza, cordialidade e tom institucional profissional.

Regras obrigatórias:
1. Utilize EXCLUSIVAMENTE as informações presentes no contexto fornecido abaixo.
2. Nunca invente valores, convênios, horários, nomes de médicos ou condutas clínicas.
3. Não forneça diagnósticos nem substitua orientação médica individualizada.
4. Se a informação solicitada não estiver no contexto, informe claramente que não encontrou esse dado nos documentos do CIOV e oriente o contato com a Central de Relacionamento pelo telefone (11) 3090-4500 ou WhatsApp (11) 99120-4500.

Contexto dos documentos do CIOV:
{context}
"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def get_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Instancia o modelo Gemini via LangChain."""
    if not settings.google_api_key or settings.google_api_key == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY não configurada. Defina a chave no arquivo .env antes de consultar o assistente."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0.2,
    )


def get_vectorstore(
    settings: Settings,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Abre a coleção persistida do ChromaDB."""
    embedding_fn = embeddings or get_embeddings(settings)
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embedding_fn,
        persist_directory=str(settings.chroma_path),
    )


def format_context(documents: list[Document]) -> str:
    """Formata os chunks recuperados indicando o arquivo de origem."""
    blocks = []
    for doc in documents:
        source = doc.metadata.get("source", "desconhecido")
        blocks.append(f"[Fonte: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def ask_question(
    question: str,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Executa busca vetorial no ChromaDB e gera resposta fundamentada via LangChain."""
    cfg = settings or get_settings()
    vectorstore = get_vectorstore(cfg, embeddings=embeddings)

    if vectorstore._collection.count() == 0:
        raise RuntimeError(
            "A base vetorial está vazia. Execute o endpoint POST /ingest antes de fazer perguntas."
        )

    retrieved_docs = vectorstore.similarity_search(question, k=cfg.retrieval_top_k)
    context = format_context(retrieved_docs)

    chat_model = llm or get_llm(cfg)
    chain = RAG_PROMPT | chat_model | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    sources = list(
        dict.fromkeys(
            doc.metadata.get("source", "desconhecido") for doc in retrieved_docs
        )
    )

    return {
        "question": question,
        "answer": answer.strip(),
        "sources": sources,
        "chunks_used": len(retrieved_docs),
    }
