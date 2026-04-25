from __future__ import annotations

import os
import shutil

import gradio as gr

from rag.loader import load_pdf
from rag.vector_store import add_chunks, get_all_sources, has_source

DOCS_FOLDER = "docs"


def _upload_pdf(file_path: str | None):
    if not file_path:
        return "Please upload a PDF file.", [[source] for source in get_all_sources()]

    os.makedirs(DOCS_FOLDER, exist_ok=True)
    filename = os.path.basename(file_path)
    destination = os.path.join(DOCS_FOLDER, filename)

    if has_source(filename):
        return (
            f"{filename} is already indexed. No duplicate chunks were added.",
            [[source] for source in get_all_sources()],
        )

    shutil.copyfile(file_path, destination)
    chunks = load_pdf(destination)
    added = add_chunks(chunks)
    return (
        f"Indexed {filename} successfully. Added {added} chunks to the live FAISS store.",
        [[source] for source in get_all_sources()],
    )


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Upload and index a new PDF\n"
            "New uploads are chunked and appended directly to the live FAISS index without restarting the app."
        )

        file_input = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
        upload_button = gr.Button("Index PDF", variant="primary")
        status = gr.Textbox(label="Status", lines=4)
        indexed_docs = gr.Dataframe(
            headers=["Indexed Documents"],
            datatype=["str"],
            label="Current Indexed Sources",
            interactive=False,
        )

        upload_button.click(_upload_pdf, inputs=file_input, outputs=[status, indexed_docs])

    return tab
