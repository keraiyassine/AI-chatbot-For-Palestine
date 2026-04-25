from __future__ import annotations

import gradio as gr

from rag.retriever import compare_documents, get_document_choices


def _refresh_choices():
    choices = get_document_choices()
    return gr.update(choices=choices), gr.update(choices=choices)


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Compare two indexed documents\n"
            "Ask the same grounded question against two selected sources and inspect the evidence side by side."
        )

        with gr.Row():
            source_a = gr.Dropdown(label="Document A", choices=get_document_choices())
            source_b = gr.Dropdown(label="Document B", choices=get_document_choices())
            refresh_button = gr.Button("Refresh Documents")

        question = gr.Textbox(
            label="Comparison Question",
            placeholder="What does each document say about ...?",
            lines=3,
        )
        run_button = gr.Button("Compare", variant="primary")

        with gr.Row():
            answer_a = gr.Textbox(label="Answer from Document A", lines=10)
            answer_b = gr.Textbox(label="Answer from Document B", lines=10)

        citations = gr.Textbox(label="Citations", lines=5)

        refresh_button.click(_refresh_choices, outputs=[source_a, source_b])
        run_button.click(
            compare_documents,
            inputs=[question, source_a, source_b],
            outputs=[answer_a, answer_b, citations],
        )

    return tab
