from __future__ import annotations

import gradio as gr

from rag.retriever import generate_map_html, get_document_choices, get_map_dataframe


def _refresh_choices():
    return gr.update(choices=["All Documents"] + get_document_choices())


def _render_map(source: str):
    selected = None if source == "All Documents" else source
    return generate_map_html(selected), get_map_dataframe(selected)


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Palestine Crisis Map — Severity & Destruction Tracker\n"
            "This map extracts **Palestine-specific locations** from the documents and scores each mention by severity:\n"
            "- **Critical** (dark red): mass destruction, bombing, deaths, siege, starvation\n"
            "- **High** (crimson): attacks, injuries, clashes, raids\n"
            "- **Moderate** (orange): checkpoints, barriers, settlements, closures\n"
            "- **Low** (green): general mentions\n\n"
            "**Marker size** = total severity score. **Heat layer** = destruction intensity.\n"
            "Click any marker to see dates, source citations, and the surrounding context snippet."
        )

        with gr.Row():
            source = gr.Dropdown(
                label="Document Scope",
                choices=["All Documents"] + get_document_choices(),
                value="All Documents",
            )
            refresh_button = gr.Button("Refresh Documents")
            render_button = gr.Button("Build Map", variant="primary")

        map_html = gr.HTML(label="Palestine Severity Map")
        location_table = gr.Dataframe(
            label="Extracted Locations with Severity & Dates",
            interactive=False,
            wrap=True,
        )

        refresh_button.click(_refresh_choices, outputs=source)
        render_button.click(_render_map, inputs=source, outputs=[map_html, location_table])

    return tab
