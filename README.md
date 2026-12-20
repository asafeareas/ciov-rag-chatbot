<p align="center">
  <img src="assets/ciov-icon.png" alt="Centro Integrado de Oncologia Vitalis (CIOV)" width="128" />
</p>

# CIOV RAG Chatbot — Centro Integrado de Oncologia Vitalis

Assistente inteligente baseado em **RAG (Retrieval-Augmented Generation)** desenvolvido para responder dúvidas de pacientes e familiares sobre o **Centro Integrado de Oncologia Vitalis (CIOV)** com base exclusivamente em sua documentação institucional, sempre retornando as fontes consultadas.

## Stack Tecnológica

- **API REST:** FastAPI + Pydantic v2 + Uvicorn
- **Orquestração RAG:** LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-chroma`)
- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite` e `models/gemini-embedding-001`)
- **Banco Vetorial:** ChromaDB (persistência local em disco)
- **Testes:** Pytest + FastAPI `TestClient`

## Arquitetura

```mermaid
flowchart LR
    A["docs/*.md"] --> B["POST /ingest<br/>Chunking + Gemini Embeddings"]
    B --> C[("ChromaDB<br/>(chroma_db/)")]
    D["POST /ask<br/>Pergunta do paciente"] --> E["Busca Semântica<br/>Top-K chunks"]
    C --> E
    E --> F["LangChain Prompt +<br/>Gemini 3.5 Flash-Lite"]
    F --> G["Resposta fundamentada<br/>+ fontes consultadas"]
```

## Estrutura do Projeto

```text
ciov-rag-chatbot/
├── app/
│   ├── __init__.py
│   ├── config.py        # Configurações via variáveis de ambiente (.env)
│   ├── ingest.py        # Leitura dos .md, chunking e indexação idempotente no ChromaDB
│   ├── rag.py           # Busca vetorial e cadeia RAG no LangChain com citação de fontes
│   ├── schemas.py       # Contratos Pydantic (requests/responses)
│   └── main.py          # Endpoints FastAPI (/health, /ingest, /ask)
├── assets/
│   └── ciov-icon.png    # Ícone institucional do projeto CIOV (PNG transparente)
├── docs/                # Base de conhecimento institucional do CIOV (5 arquivos .md)
├── tests/               # Testes automatizados (ingestão, cadeia RAG e API)
├── .env.example
├── pytest.ini
└── requirements.txt
```

## Base de Conhecimento (`docs/`)

| Arquivo | Conteúdo |
| --- | --- |
| [`docs/tratamentos.md`](docs/tratamentos.md) | Especialidades clínicas, quimioterapia, imunoterapia, terapia-alvo, hormonioterapia, preparo prévio e programas multidisciplinares. |
| [`docs/consultas_e_agendamento.md`](docs/consultas_e_agendamento.md) | Horários de funcionamento, canais de agendamento, documentos necessários, política de cancelamento e telemedicina. |
| [`docs/convenios_e_valores.md`](docs/convenios_e_valores.md) | Convênios aceitos, reembolso assistido, tabela de valores particulares, formas de pagamento e prazos de autorização. |
| [`docs/equipe.md`](docs/equipe.md) | Corpo clínico (CRM/RQE, áreas de foco e dias de atendimento) e equipe multidisciplinar de cuidado integral. |
| [`docs/faq_e_localizacao.md`](docs/faq_e_localizacao.md) | Endereço, metrô, estacionamento, estrutura física e perguntas frequentes dos pacientes. |

## Como Executar Localmente

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone https://github.com/asafeareas/ciov-rag-chatbot.git
cd ciov-rag-chatbot
python -m venv .venv
```

Ative o ambiente virtual:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

### 2. Instalar dependências e configurar o `.env`

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edite o arquivo `.env` e adicione sua chave do Google AI Studio em `GOOGLE_API_KEY`.

### 3. Subir a API

```bash
uvicorn app.main:app --reload
```

Acesse a documentação interativa (Swagger UI) em: `http://127.0.0.1:8000/docs`

### 4. Indexar os documentos e fazer perguntas

1. **Verificar saúde da API (`GET /health`):**
   ```bash
   curl http://127.0.0.1:8000/health
   ```

2. **Indexar a base de conhecimento (`POST /ingest`):**
   ```bash
   curl -X POST http://127.0.0.1:8000/ingest
   ```

3. **Consultar o assistente (`POST /ask`):**
   ```bash
   curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Quais convênios o CIOV aceita e qual o valor da primeira consulta particular?"}'
   ```

## Testes Automatizados

Os testes validam o carregamento dos documentos, a idempotência da ingestão no ChromaDB, a cadeia RAG e os endpoints FastAPI sem consumir cota da API externa:

```bash
pytest -v
```

## Status do Projeto

- [x] Definição de escopo e identidade da clínica (**CIOV**)
- [x] Criação e versionamento da base de documentos em Markdown (`docs/`)
- [x] Setup de dependências e configuração centralizada (`app/config.py`)
- [x] Pipeline de ingestão idempotente com LangChain + ChromaDB (`app/ingest.py`)
- [x] Cadeia RAG com prompt restrito ao contexto e citação de fontes (`app/rag.py`)
- [x] API REST com FastAPI + schemas Pydantic + testes automatizados (`app/main.py`)
- [x] Documentação final (`README.md`)
