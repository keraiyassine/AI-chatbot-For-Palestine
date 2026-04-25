from __future__ import annotations

import gradio as gr
import pandas as pd

from rag.retriever import analyze_query, answer_query, translate


LANGUAGE_TO_CODE = {
    "Original": None,
    "English": "en",
    "Arabic": "ar",
}


def _run_analysis(question: str, output_language: str):
    response = answer_query(question)
    dataframe, summary = analyze_query(question)
    
    source_lang = response["language"]
    source_code = "ar" if source_lang == "Arabic" else "en"
    target_code = LANGUAGE_TO_CODE[output_language]
    
    print(f"[DEBUG] Source language: {source_lang}, code: {source_code}")
    print(f"[DEBUG] Target language selection: {output_language}, code: {target_code}")
    
    original_answer = response["answer"]
    translated_answer = original_answer
    translated_summary = summary
    
    if target_code and target_code != source_code:
        print(f"[DEBUG] Translating from {source_code} to {target_code}")
        # Translate the answer
        translated_answer = translate(original_answer, source_code, target_code)
        print(f"[DEBUG] Translated answer length: {len(translated_answer)}")
        # Translate the answer preview in summary
        preview_start = summary.find("Answer preview: ")
        if preview_start != -1:
            preview_text = summary[preview_start + len("Answer preview: "):]
            translated_preview = translate(preview_text, source_code, target_code)
            translated_summary = summary[:preview_start] + "Answer preview: " + translated_preview
        # Translate dataframe excerpts
        if not dataframe.empty and "excerpt" in dataframe.columns:
            dataframe = dataframe.copy()
            dataframe["excerpt"] = dataframe["excerpt"].apply(
                lambda text: translate(str(text), source_code, target_code) if pd.notna(text) else text
            )
    else:
        print(f"[DEBUG] Skipping translation (target: {target_code}, same: {target_code == source_code})")
    
    return original_answer, translated_answer, dataframe, translated_summary


def build_tab():
    with gr.Blocks() as tab:
        gr.Markdown(
            "## Retrieval and discourse analysis\n"
            "Inspect how the query was interpreted, which chunks were retrieved, and optionally auto-translate the answer."
        )

        question = gr.Textbox(
            label="Question",
            placeholder="Enter a question to inspect the retrieval pipeline...",
            lines=3,
        )
        output_language = gr.Radio(
            choices=["Original", "English", "Arabic"],
            value="Original",
            label="Translate Answer To",
        )
        run_button = gr.Button("Analyze", variant="primary")

        original_answer = gr.Textbox(label="Original Answer", lines=8)
        translated_answer = gr.Textbox(label="Translated Answer", lines=8)
        analysis_summary = gr.Textbox(label="Pipeline Summary", lines=6)
        retrieved_chunks = gr.Dataframe(
            label="Retrieved Chunks",
            wrap=True,
            interactive=False,
        )

        run_button.click(
            _run_analysis,
            inputs=[question, output_language],
            outputs=[original_answer, translated_answer, retrieved_chunks, analysis_summary],
        )

    return tab
