from __future__ import annotations

import gradio as gr

from rag.retriever import (
    build_entity_frequency_figure,
    build_sentiment_trend_figure,
    build_similarity_matrix_figure,
    get_corpus_overview,
    get_document_list,
    get_statistics_dataframe,
)


import pandas as pd


def _load_statistics():
    doc_list = get_document_list()
    return (
        get_corpus_overview(),
        pd.DataFrame(doc_list) if doc_list else pd.DataFrame(columns=["Document Name", "Chunks", "Pages", "Page Range"]),
        get_statistics_dataframe(),
        build_sentiment_trend_figure(),
        build_entity_frequency_figure(),
        build_similarity_matrix_figure(),
    )


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Corpus statistics and advanced analytics\n"
            "This view combines base corpus metrics with the bonus sentiment trend, entity frequency, and document similarity matrix."
        )

        refresh_button = gr.Button("Refresh Statistics", variant="primary")
        
        with gr.Row():
            overview = gr.Textbox(label="Corpus Overview", lines=3, scale=2)
            doc_count = gr.Number(label="Total Documents", interactive=False, scale=1)
        
        gr.Markdown("### Loaded Documents")
        doc_list_table = gr.Dataframe(
            label="Indexed PDFs",
            wrap=True,
            interactive=False,
        )
        
        stats_table = gr.Dataframe(label="Document Statistics", wrap=True, interactive=False)
        
        with gr.Row():
            sentiment_plot = gr.Plot(label="Sentiment Trend")
            entity_plot = gr.Plot(label="Entity Frequency")
        
        similarity_plot = gr.Plot(label="Similarity Matrix")

        def _update_with_count(overview_text, doc_df, *rest):
            count = len(doc_df) if isinstance(doc_df, pd.DataFrame) and not doc_df.empty else 0
            return (overview_text, count, doc_df, *rest)

        refresh_button.click(
            _load_statistics,
            outputs=[overview, doc_list_table, stats_table, sentiment_plot, entity_plot, similarity_plot],
        )

    return tab
