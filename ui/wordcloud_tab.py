from __future__ import annotations

import gradio as gr

from rag.retriever import build_wordcloud_figure, get_document_choices


def _refresh_choices():
    return gr.update(choices=["All Documents"] + get_document_choices())


def _render_wordcloud(source: str):
    selected = None if source == "All Documents" else source
    return build_wordcloud_figure(selected)


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Word cloud\n"
            "Visualize the most prominent words across all indexed documents or a single selected source."
        )

        with gr.Row():
            source = gr.Dropdown(
                label="Document Scope",
                choices=["All Documents"] + get_document_choices(),
                value="All Documents",
            )
            refresh_button = gr.Button("Refresh Documents")
            render_button = gr.Button("Render Word Cloud", variant="primary")

        wordcloud_plot = gr.Plot(label="Word Cloud")

        refresh_button.click(_refresh_choices, outputs=source)
        render_button.click(_render_wordcloud, inputs=source, outputs=wordcloud_plot)

    return tab
