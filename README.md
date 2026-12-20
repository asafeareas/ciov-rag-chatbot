# CIOV RAG Chatbot — Centro Integrado de Oncologia Vitalis

Assistente inteligente baseado em **RAG (Retrieval-Augmented Generation)** desenvolvido para responder dúvidas de pacientes e familiares sobre o **Centro Integrado de Oncologia Vitalis (CIOV)** com base em sua documentação institucional oficial.

## Arquitetura Planejada

- **API:** FastAPI + Pydantic + Uvicorn
- **Orquestração RAG:** LangChain
- **LLM & Embeddings:** Google Gemini API (`google-genai`)
- **Banco Vetorial:** ChromaDB (persistência local)

### Endpoints do MVP
- `POST /ingest` — Carrega os documentos em `docs/`, aplica chunking com LangChain, gera embeddings via Gemini e indexa no ChromaDB.
- `POST /ask` — Recebe uma pergunta, recupera os trechos mais relevantes e retorna a resposta fundamentada junto com as fontes consultadas.
- `GET /health` — Verificação de status da API.

## Base de Conhecimento (`docs/`)

Os documentos institucionais fictícios do **CIOV** usados como fonte de dados para o RAG estão organizados em `docs/`:

| Arquivo | Conteúdo |
| --- | --- |
| [`docs/tratamentos.md`](docs/tratamentos.md) | Especialidades clínicas, modalidades terapêuticas (quimioterapia, imunoterapia, terapia-alvo, hormonioterapia), preparo prévio e programas multidisciplinares. |
| [`docs/consultas_e_agendamento.md`](docs/consultas_e_agendamento.md) | Horários de funcionamento, canais de agendamento, tipos de consulta, documentos necessários, política de cancelamento e telemedicina. |
| [`docs/convenios_e_valores.md`](docs/convenios_e_valores.md) | Convênios aceitos, reembolso assistido, tabela de valores particulares, formas de pagamento e prazos de autorização. |
| [`docs/equipe.md`](docs/equipe.md) | Corpo clínico (CRM/RQE, áreas de foco e dias de atendimento) e equipe multidisciplinar de cuidado integral. |
| [`docs/faq_e_localizacao.md`](docs/faq_e_localizacao.md) | Endereço, transporte, estacionamento, estrutura física e perguntas frequentes dos pacientes. |

## Status do Projeto

- [x] Definição de escopo e identidade da clínica (**CIOV**)
- [x] Criação e versionamento da base de documentos em Markdown (`docs/`)
- [ ] Implementação do pipeline de ingestão (`LangChain` + `ChromaDB` + `Gemini`)
- [ ] Implementação da API REST (`FastAPI`)
