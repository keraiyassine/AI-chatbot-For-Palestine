---
title: AI for Palestine Smart Library
emoji: 📚
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 4.36.1
app_file: app.py
pinned: false
license: mit
---

# AI for Palestine Smart Library

**RAG-powered bilingual chatbot for the Palestinian cause**

## Overview

This application provides grounded question answering over 15 official documents (9 English + 6 Arabic) about Palestine. Built for the **AI for Palestine Smart Library Competition**.

## Key Features

- **Anti-Hallucination**: Strict validation before LLM calls, citations required
- **Bilingual**: Auto-detects English/Arabic, responds in query language
- **Dual Models**: Qwen3-30B-A3B-Thinking (primary) vs gpt-oss-120b (comparison)
- **10 Tabs**: Chat, Analysis, Compare, Summary, Map, Timeline, Word Cloud, Statistics, Upload, About
- **Vector DB**: FAISS with multilingual-e5 embeddings (free, in-memory)
- **Live Upload**: Add new PDFs without restarting

## How to Use

1. **Smart Chat**: Ask questions in English or Arabic
2. **Select Model**: Choose Qwen3 (recommended) or gpt-oss-120b
3. **View Citations**: Every answer shows document name + page number
4. **Compare Models**: See both models answer side-by-side
5. **Upload PDF**: Add new documents to the knowledge base

## Technical Stack

| Component  | Technology                      |
| ---------- | ------------------------------- |
| Vector DB  | FAISS (`IndexFlatIP`)           |
| Embeddings | `intfloat/multilingual-e5-base` |
| LLM        | AI-Grid API (Qwen3 + gpt-oss)   |
| UI         | Gradio                          |
| Languages  | Python 3.10+                    |

## Anti-Hallucination Guarantees

- **Validator**: Blocks weak retrieval before LLM call
- **Strict Prompt**: "Use ONLY provided context"
- **Fallback**: Extractive answer if LLM says "not found"
- **Citations**: Every claim cites source document + page

## Example Questions

**Should answer:**

- "What does UN Resolution 194 say about refugees?"
- "What are the key points of the Oslo Accords?"
- "ما هي أسباب النكبة؟" (Arabic)

**Should reject (trap test):**

- "What is the capital of France?" → "Not found in documents"
- "Hello!" → Rejected (small talk)

---

**Built for**: AI for Palestine Smart Library Competition  
**License**: MIT
