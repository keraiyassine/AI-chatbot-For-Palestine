from __future__ import annotations

import gradio as gr

from rag.retriever import get_document_choices, summarize_document


def _refresh_choices():
    return gr.update(choices=get_document_choices())


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Summarize a document\n"
            "Generate a grounded summary from the indexed chunks of a selected PDF."
        )

        with gr.Row():
            source = gr.Dropdown(label="Document", choices=get_document_choices())
            language = gr.Radio(
                choices=["English", "Arabic"],
                value="English",
                label="Summary Language",
            )
            refresh_button = gr.Button("Refresh Documents")

        summarize_button = gr.Button("Summarize", variant="primary")
        summary = gr.Textbox(label="Summary", lines=14)

        refresh_button.click(_refresh_choices, outputs=source)
        summarize_button.click(summarize_document, inputs=[source, language], outputs=summary)

    return tab
