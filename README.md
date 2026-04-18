# 🚀 Agentic RAG Assistant

An intelligent AI system combining **Retrieval-Augmented Generation (RAG)** with a **ReAct-style agentic loop** — supports both **Ollama (local/free)** and **Claude (Anthropic API)** via a single config switch.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
FastAPI (/query or /rag)
    │
    ▼
Agent (ReAct Loop)
    ├─ Thought: LLM reasons about the query
    ├─ Act: selects tool → calculator / doc_retriever / web_search
    ├─ Observe: receives tool result
    └─ Synthesize: LLM generates final grounded answer
              │
              ▼
         LLM Adapter
         ├─ Ollama (local)
         └─ Claude (Anthropic API)
```

---

## 📂 Project Structure

```
agentic-rag-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI entry point — all routes
│   ├── agent.py          # ReAct agent loop
│   ├── rag_pipeline.py   # Document ingestion, FAISS indexing, retrieval
│   ├── tools.py          # Calculator, doc_retriever, web_search tools
│   └── llm_adapter.py    # Unified LLM interface (Ollama + Claude)
├── data/
│   └── documents/        # Drop PDFs / TXTs here for ingestion
├── embeddings/
│   └── faiss_index/      # Auto-generated vector index
├── .env.example          # Configuration template
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Component     | Technology                              |
|---------------|-----------------------------------------|
| LLM (local)   | Ollama — LLaMA3 / Mistral               |
| LLM (cloud)   | Anthropic Claude (claude-sonnet-4)      |
| Framework     | FastAPI                                 |
| Vector DB     | FAISS (CPU)                             |
| Embeddings    | sentence-transformers (all-MiniLM-L6-v2)|
| Agent Pattern | ReAct (Reason + Act)                    |
| Language      | Python 3.10+                            |

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/agentic-rag-assistant.git
cd agentic-rag-assistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — set LLM_PROVIDER=ollama or LLM_PROVIDER=claude
```

### 4. (Optional) Start Ollama for local inference

```bash
# Install from https://ollama.com then:
ollama run llama3
```

### 5. Run the API server

```bash
uvicorn app.main:app --reload
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 🔌 API Endpoints

| Method | Path            | Description                              |
|--------|-----------------|------------------------------------------|
| GET    | /health         | Service health + LLM info               |
| POST   | /query          | Full agentic query (ReAct loop)          |
| POST   | /rag            | Direct RAG query (faster)               |
| POST   | /ingest/text    | Add raw text to knowledge base          |
| POST   | /ingest/file    | Upload PDF / TXT file                   |
| POST   | /index/build    | (Re)build FAISS index from documents/   |
| GET    | /index/stats    | Index statistics                        |

---

## 📡 Example Requests

### Agentic Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RAG and how does it reduce hallucinations?"}'
```

### Math Calculation
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is 15% of 2340?"}'
```

### Upload a Document
```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@my_notes.pdf"
```

### Direct RAG
```bash
curl -X POST http://localhost:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key ML algorithms?"}'
```

---

## 🔄 Switching to Claude

In your `.env`:
```
LLM_PROVIDER=claude
ANTHROPIC_API_KEY=your_key_here
CLAUDE_MODEL=claude-sonnet-4-20250514
```

No code changes required — the `llm_adapter.py` handles routing automatically.

---

## 🛠️ Tools

| Tool           | Triggered by                            |
|----------------|-----------------------------------------|
| `calculator`   | Math expressions, percentages, numbers  |
| `doc_retriever`| Document/knowledge questions            |
| `web_search`   | "latest", "current", "news" queries     |

To add a new tool, add it to `app/tools.py` `TOOLS` dict and it's automatically available to the agent.

---

## 📊 Evaluation Metrics

- **Response accuracy** — grounded via RAG context
- **Hallucination reduction** — agent only answers from retrieved context
- **Latency** — tracked per endpoint via FastAPI
- **Cost** — $0 with Ollama; Claude API billed per token

---

## 🔧 Future Improvements

- [ ] Multi-LLM routing (cheapest model first, escalate for complexity)
- [ ] Persistent memory (conversation history across sessions)
- [ ] Streamlit / React UI
- [ ] Reranking retrieved chunks (cross-encoder)
- [ ] Async batch ingestion pipeline
- [ ] Auth + multi-user support

---

## 📄 License

MIT
