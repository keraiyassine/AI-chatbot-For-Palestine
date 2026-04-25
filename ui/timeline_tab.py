from __future__ import annotations

import gradio as gr

from rag.retriever import build_timeline_figure, get_document_choices, get_timeline_dataframe


def _refresh_choices():
    return gr.update(choices=["All Documents"] + get_document_choices())


def _build_timeline(source: str):
    selected = None if source == "All Documents" else source
    return build_timeline_figure(selected), get_timeline_dataframe(selected)


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Timeline extraction\n"
            "Dates are extracted from the indexed text and arranged into a document timeline."
        )

        with gr.Row():
            source = gr.Dropdown(
                label="Document Scope",
                choices=["All Documents"] + get_document_choices(),
                value="All Documents",
            )
            refresh_button = gr.Button("Refresh Documents")
            build_button = gr.Button("Generate Timeline", variant="primary")

        timeline_plot = gr.Plot(label="Timeline Plot")
        timeline_table = gr.Dataframe(label="Extracted Dates", wrap=True, interactive=False)

        refresh_button.click(_refresh_choices, outputs=source)
        build_button.click(_build_timeline, inputs=source, outputs=[timeline_plot, timeline_table])

    return tab
