# AI for Palestine Smart Library — Architecture Documentation

## System Overview

A Retrieval-Augmented Generation (RAG) chatbot built for the **AI for Palestine Smart Library Competition**. The system answers questions exclusively from 15 official PDF documents (9 English, 6 Arabic) with strict anti-hallucination guarantees.

---

## Core Requirements Checklist

| Requirement | Implementation | Status |
|-------------|---------------|--------|
| **15 PDF Documents** | Loaded from `docs/` folder on startup | ✅ |
| **Vector Database** | FAISS (`faiss.IndexFlatIP`) with `intfloat/multilingual-e5-base` embeddings | ✅ |
| **Bilingual (EN/AR)** | Auto-detection + response in query language | ✅ |
| **Anti-Hallucination** | Validator layer + strict system prompt + extractive fallback | ✅ |
| **Citations** | Document name + page number for every answer | ✅ |
| **10 Mandatory Tabs** | Chat, Analysis, Compare, Summary, Map, Timeline, Word Cloud, Stats, Upload, About | ✅ |
| **Live PDF Upload** | Append new documents without restart | ✅ |
| **Free Deployment** | FAISS in-memory, Gradio UI, no paid hosting | ✅ |
| **Model Comparison** | Qwen3-30B-A3B-Thinking vs gpt-oss-120b side-by-side | ✅ |

---

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                               │
│  (Gradio: 10 tabs — Chat, Analysis, Compare, Summary, Map, etc.)  │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         RAG PIPELINE                                 │
│                                                                      │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────────────┐   │
│  │   Query     │───▶│   Language   │───▶│   Query Rewrite     │   │
│  │   Input     │    │  Detection   │    │   (en/ar support)   │   │
│  └─────────────┘    └──────────────┘    └─────────────────────┘   │
│                                                  │                  │
│                              ┌───────────────────┘                  │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │              FAISS VECTOR SEARCH                            │    │
│  │  • Embedding: intfloat/multilingual-e5-base                 │    │
│  │  • Index: faiss.IndexFlatIP (inner product)                  │    │
│  │  • Prefix: "query: " for search, "passage: " for docs       │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │              VALIDATOR AGENT                                │    │
│  │                                                              │    │
│  │  Checks:                                                     │    │
│  │  1. Small talk rejection (greetings, etc.)                  │    │
│  │  2. Similarity threshold (cosine > 0.35)                   │    │
│  │  3. Lexical overlap (short queries must share keywords)     │    │
│  │                                                              │    │
│  │  ❌ FAIL → "Not found in documents" (bilingual)              │    │
│  │  ✅ PASS → Continue to LLM                                   │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │              LLM GENERATION                                  │    │
│  │                                                              │    │
│  │  Primary Model: Qwen3-30B-A3B-Thinking (Recommended)        │    │
│  │  Secondary: gpt-oss-120b                                    │    │
│  │  Endpoint: AI-Grid OpenAI-compatible API                    │    │
│  │                                                              │    │
│  │  System Prompt: "Use ONLY provided context.                 │    │
│  │                 If not found, reply EXACTLY: [not found msg]" │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │              POST-PROCESSING                                 │    │
│  │                                                              │    │
│  │  • If LLM returns "not found" → Extractive fallback         │    │
│  │  • Language coercion (force output = input language)        │    │
│  │  • Citation attachment (doc name + page)                    │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │              USER RESPONSE                                   │    │
│  │  • Grounded answer with citations                           │    │
│  │  • Or: "Not found in documents" / "لم يتم العثور..."         │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Module Structure

```
ai-powered-chatbot-For-Palestine/
│
├── app.py                      # Main entrypoint, Gradio UI, 10 tabs
├── requirements.txt            # Python dependencies
├── .env                        # API keys (AI-Grid, HF)
├── README.md                   # User documentation
├── ARCHITECTURE.md             # This file
│
├── docs/                       # 15 PDF documents
│   ├── (9 English PDFs)
│   └── (6 Arabic PDFs)
│
├── rag/                        # Retrieval-Augmented Generation
│   ├── loader.py               # PDF text extraction, chunking
│   ├── vector_store.py         # FAISS index management
│   └── retriever.py            # Main RAG pipeline (search → answer)
│
├── generator/                  # LLM integration
│   └── llm.py                  # AI-Grid client, retry logic
│
├── agents/                     # Specialized AI agents
│   ├── language_agent.py       # EN/AR detection
│   ├── query_agent.py          # Query rewriting
│   ├── validator_agent.py      # Relevance validation
│   └── citation_agent.py       # Source extraction
│
└── ui/                         # Gradio UI tabs
    ├── chat_tab.py             # Smart Chat + model toggle
    ├── analysis_tab.py         # Discourse analysis
    ├── compare_tab.py          # Document comparison
    ├── summary_tab.py          # Auto-summarization
    ├── map_tab.py              # Palestine crisis map
    ├── timeline_tab.py         # Event timeline
    ├── wordcloud_tab.py        # Entity visualization
    ├── stats_tab.py            # Corpus analytics
    ├── upload_tab.py           # Live PDF upload
    ├── about_tab.py            # Technical info
    └── theme.css               # Palestine-themed styling
```

---

## Key Components

### 1. Vector Store (`rag/vector_store.py`)

```python
# FAISS in-memory index
_index: faiss.IndexFlatIP  # Inner product for normalized embeddings
_model: SentenceTransformer("intfloat/multilingual-e5-base")

# E5 model requires prefixes:
# - Search queries: "query: " + text
# - Document passages: "passage: " + text
```

**Why FAISS?**
- Free, open-source, no external hosting
- In-memory = fast retrieval
- Supports live updates (add new PDFs without rebuild)

### 2. Validator (`agents/validator_agent.py`)

**Purpose**: Block hallucination at the source

**Logic**:
```
IF query is small talk ("hello", "how are you"):
    → REJECT

IF similarity_score < 0.35:
    → REJECT

IF short_query AND no_lexical_overlap:
    → REJECT (prevents "France" matching "Paris" by chance)

ELSE:
    → APPROVE top_k results as "approved_results"
```

### 3. LLM Client (`generator/llm.py`)

**Models**:
- **Primary**: `Qwen3-30B-A3B-Thinking` (better performance, recommended)
- **Secondary**: `gpt-oss-120b` (alternative)

**Features**:
- Exponential backoff retry (2^attempt seconds on rate limit)
- Strict system prompt forbidding outside knowledge
- Temperature 0.2 for deterministic answers

### 4. Language Handling

```python
# Auto-detection
def detect_language(text: str) -> dict:
    # Arabic Unicode range check
    if re.search(r"[\u0600-\u06FF]", text):
        return {"label": "Arabic", "code": "ar"}
    return {"label": "English", "code": "en"}

# Bilingual responses
NOT_FOUND_MSG = {
    "English": "Not found in the provided documents.",
    "Arabic": "لم يتم العثور على هذه المعلومات في الوثائق المقدمة."
}
```

---

## Data Flow Example

**Input**: `"ما هي أسباب النكبة؟"` (Arabic: "What caused the Nakba?")

```
1. Language Detection → Arabic

2. Query Rewrite → "أسباب النكبة 1948 Palestine war causes"

3. FAISS Search → Top 6 chunks from Nakba documents
   Scores: [0.82, 0.78, 0.74, 0.71, 0.68, 0.65]

4. Validator → PASS (scores > 0.35, lexical overlap confirmed)

5. LLM Call (Qwen3) with system prompt + context chunks
   
6. Post-processing:
   - Check if LLM returned "not found" → No
   - Coerce to Arabic → Already Arabic
   - Attach citations → "[Document: Nakba_1948.pdf, Page: 12]"

7. Response:
   "وفقًا للوثائق المقدمة، تشير الأسباب الرئيسية للنكبة إلى..."
   
   المصادر:
   • Nakba_1948.pdf — Page 12
   • Palestinian_History.pdf — Page 45
```

---

## Anti-Hallucination Guarantees

| Layer | Mechanism |
|-------|-----------|
| **Retrieval** | FAISS semantic search with similarity threshold |
| **Validation** | Explicit relevance check before LLM call |
| **Prompting** | System prompt: "ONLY use provided context" |
| **Fallback** | If LLM returns "not found", build extractive answer from chunks |
| **Citation** | Every claim must cite source doc + page |

**Trap Test Example**:
- **Query**: "What is the capital of France?"
- **Expected**: "Not found in the provided documents."
- **Why**: No PDF mentions France → retrieval fails → validator blocks → safe "not found" response

---

## Deployment

**Platform**: Hugging Face Spaces (free tier)

**Requirements**:
- FAISS (in-memory) — no database hosting costs
- Gradio UI — runs in-browser
- AI-Grid API — external LLM endpoint

**Environment Variables**:
```env
AIGRID_API_KEY_PRIMARY=sk-...
AIGRID_API_KEY_SECONDARY=sk-...
MODEL_PRIMARY=Qwen3-30B-A3B-Thinking
MODEL_SECONDARY=gpt-oss-120b
AIGRID_BASE_URL=http://app.ai-grid.io:4000/v1
HF_TOKEN=hf_...  # For embeddings download
```

---

## Performance Characteristics

| Metric | Value |
|--------|-------|
| Embedding Model | `intfloat/multilingual-e5-base` (278MB) |
| Embedding Dim | 768 |
| Chunk Size | 512 tokens / 128 overlap |
| Retrieval Top-K | 6 chunks |
| LLM Timeout | 30s per request |
| Retry Backoff | 2^attempt seconds (max 3 retries) |
| FAISS Index Type | Flat IP (exact search) |

---

## Future Enhancements

Potential improvements (not required for competition):
- HNSW index for faster retrieval (10k+ chunks)
- Query caching with Redis
- Streaming LLM responses
- Multi-turn conversation context
- PDF preview on citation click

---

## Contact

Built for **AI for Palestine Smart Library Competition**
- Vector Database: **FAISS**
- LLM Provider: **AI-Grid**
- UI Framework: **Gradio**
