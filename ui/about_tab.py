from __future__ import annotations

import gradio as gr


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            """
## About This App

This Gradio application is a multilingual document intelligence workspace built around a FAISS-backed retrieval pipeline.

### Core behavior
- Startup indexing loads every PDF in `docs/` into the live vector store.
- Queries are rewritten, embedded with the required `query: ` prefix, and matched against chunk embeddings created with the required `passage: ` prefix.
- A validator blocks weak retrieval results before any LLM call.
- The LLM prompt is explicitly constrained to the retrieved evidence only.

### Included capabilities
- Grounded chat with citations
- Model comparison (Qwen3-30B-A3B-Thinking vs gpt-oss-120b)
- Document summaries
- Retrieval analysis
- Map, timeline, word cloud, and statistics views
- Live PDF upload into the active FAISS index
- Voice transcription, text-to-speech, export, translation, and analytics bonuses
"""
        )

    return tab
