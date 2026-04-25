# AI for Palestine Smart Library — Document Intelligence Hub

A multilingual Gradio app for grounded question answering about Palestine, built for the AI for Palestine Smart Library Competition. Features analysis, comparison, summarization, crisis mapping, timeline extraction, and corpus analytics over 15 official PDF documents (English and Arabic).

## Features

- **FAISS vector database** with `intfloat/multilingual-e5-base` embeddings (in-memory, free deployment compliant)
- **Strict anti-hallucination RAG pipeline**:
  - Validator checks similarity + lexical overlap before any LLM call
  - System prompt explicitly forbids outside knowledge
  - Extractive fallback when model returns "not found"
- **Bilingual Arabic/English** — auto-detects query language, responds in same language
- **AI-Grid LLM integration** via OpenAI-compatible API:
  - Model A: `gpt-oss-120b`
  - Model B: `Qwen3-30B-A3B-Thinking`
  - Exponential backoff retry on provider overload
- **Live PDF upload** — append new documents without restarting the app
- **Bonus features**: voice I/O, translation, export (JSON/PDF), multi-model comparison, sentiment trends, entity frequency, document similarity matrix

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables in `.env` file:

```env
AIGRID_API_KEY_A=...
AIGRID_API_KEY_B=...
MODEL_A=gpt-oss-120b
MODEL_B=Qwen3-30B-A3B-Thinking
AIGRID_BASE_URL=http://app.ai-grid.io:4000/v1
HF_TOKEN=...
```

## Add PDFs

Place all 15 source PDFs inside `docs/` folder. The app loads every `.pdf` on startup (background indexing).

You can also upload a new PDF from the `Upload PDF` tab — it's chunked immediately and appended to the live FAISS index without restarting.

## Run

```bash
python app.py
```

## Vector Database

**FAISS** (`faiss.IndexFlatIP`) — compliant with competition free-deployment policy:

- In-memory vector indexing (no paid hosting required)
- Inner product similarity for normalized embeddings
- Live index updates when uploading new PDFs

## Project Structure

- `app.py` — Main Gradio app with all 10 mandatory tabs
- `rag/loader.py` — PDF text extraction and chunking
- `rag/vector_store.py` — FAISS in-memory vector index (`faiss.IndexFlatIP`)
- `rag/retriever.py` — RAG pipeline: search, validate, answer, translate
- `agents/language_agent.py` — Language detection + bilingual messages
- `agents/query_agent.py` — Query rewriting for better retrieval
- `agents/validator_agent.py` — Relevance validation + anti-hallucination guard
- `agents/citation_agent.py` — Source extraction and citation formatting
- `generator/llm.py` — AI-Grid OpenAI-compatible LLM client with retry logic
- `ui/chat_tab.py` — Smart Chat with multi-model comparison
- `ui/analysis_tab.py` — Discourse Analysis with translation
- `ui/compare_tab.py` — Document comparison side-by-side
- `ui/summary_tab.py` — Auto-summarize any document
- `ui/map_tab.py` — Palestine Crisis Map with severity scoring
- `ui/timeline_tab.py` — Historical event timeline
- `ui/wordcloud_tab.py` — Entity frequency visualization
- `ui/stats_tab.py` — Corpus analytics + similarity matrix
- `ui/upload_tab.py` — Live PDF upload without restart
- `ui/about_tab.py` — Technical stack overview

## Architecture

```
User Query
    │
    ├──► Language Detection (en/ar)
    │
    ├──► Query Rewriting
    │
    ├──► FAISS Retrieval (multilingual-e5-base)
    │       │
    ▼       ▼
Validator (similarity + lexical overlap check)
    │
    ├──► Not relevant? → "Not found in documents" (bilingual)
    │
    └──► Relevant? → LLM Call (gpt-oss-120b / Qwen3-30B-A3B-Thinking)
            │
            ├──► "Not found" response? → Extractive fallback from chunks
            │
            └──► Valid answer? → Attach citations + coerce language
                    │
                    ▼
            User receives grounded, cited answer
```

## Grounding Behavior

If a question is not supported by the indexed documents, the app returns:

- English: `Not found in the provided documents.`
- Arabic: `لم يتم العثور على هذه المعلومات في الوثائق المقدمة.`

**No external knowledge is ever injected.** The system prompt explicitly forbids using outside information. If retrieval is weak, the validator blocks the LLM call entirely.

Example trap test:

- Question: `What is the capital of France?`
- Expected response: `Not found in the provided documents.` ✓
