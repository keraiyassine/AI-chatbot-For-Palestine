from __future__ import annotations

import gradio as gr

from generator.llm import MODEL_PRIMARY, MODEL_SECONDARY
from rag.retriever import (
    answer_query,
    answer_query_with_model,
    compare_model_responses,
    export_json,
    export_pdf,
    text_to_speech,
    voice_to_text,
)


def _submit_question(question: str, history: list[dict[str, str]] | None, model_choice: str = "Auto"):
    question = (question or "").strip()
    history = list(history or [])
    if not question:
        return history, history, "", "", "English", ""

    # Use selected model or default to primary (Qwen3)
    if model_choice == "Qwen3-30B-A3B-Thinking (Recommended)":
        response = answer_query_with_model(question, MODEL_PRIMARY)
    elif model_choice == "gpt-oss-120b":
        response = answer_query_with_model(question, MODEL_SECONDARY)
    else:
        # Auto = use primary model (Qwen3)
        response = answer_query(question)
    
    history.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response["answer"]},
        ]
    )
    return (
        history,
        history,
        response["citations"],
        response["answer"],
        response["language"],
        "",
    )


def _compare_models(question: str):
    comparison = compare_model_responses(question)
    return comparison["answer_a"], comparison["answer_b"], comparison["citations"]


def _export_json(history: list[dict] | None):
    return export_json(history or [])


def _export_pdf(history: list[dict] | None):
    return export_pdf(history or [])


def _speak(answer: str, language: str):
    if not answer:
        return None
    return text_to_speech(answer, language)


def build_tab():
    with gr.Blocks() as tab:
        chat_history = gr.State([])
        last_answer = gr.State("")
        last_language = gr.State("English")

        gr.Markdown(
            "## Ask grounded questions about your indexed PDFs\n"
            "**Qwen3-30B-A3B-Thinking** is the recommended model for best accuracy. "
            "Toggle below to switch models if needed."
        )
        
        model_selector = gr.Dropdown(
            choices=[
                "Qwen3-30B-A3B-Thinking (Recommended)",
                "gpt-oss-120b",
            ],
            value="Qwen3-30B-A3B-Thinking (Recommended)",
            label="Select Model",
            interactive=True,
        )

        chatbot = gr.Chatbot(label="Chat History", height=420)

        with gr.Row():
            question = gr.Textbox(
                label="Question",
                placeholder="Ask a question about the indexed documents...",
                scale=5,
            )
            ask_button = gr.Button("Ask", variant="primary", scale=1)
            clear_button = gr.Button("Clear", scale=1)

        with gr.Row():
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Voice Input",
            )
            transcribe_button = gr.Button("Transcribe Audio")

        with gr.Row():
            compare_button = gr.Button("Compare AI-Grid Models")
            speak_button = gr.Button("Generate TTS")
            export_json_button = gr.Button("Export JSON")
            export_pdf_button = gr.Button("Export PDF")

        with gr.Row():
            model_a_box = gr.Textbox(
                label=f"⭐ Qwen3-30B-A3B-Thinking (Recommended)", 
                lines=8,
                info="Better performance, more accurate citations"
            )
            model_b_box = gr.Textbox(
                label="gpt-oss-120b", 
                lines=8,
                info="Alternative model"
            )

        citations = gr.Textbox(label="Citations", lines=4)
        audio_output = gr.Audio(label="Answer Audio")
        export_file = gr.File(label="Exported Chat File")

        ask_button.click(
            _submit_question,
            inputs=[question, chat_history, model_selector],
            outputs=[chatbot, chat_history, citations, last_answer, last_language, question],
        )
        question.submit(
            _submit_question,
            inputs=[question, chat_history, model_selector],
            outputs=[chatbot, chat_history, citations, last_answer, last_language, question],
        )
        transcribe_button.click(voice_to_text, inputs=audio_input, outputs=question)
        compare_button.click(
            _compare_models,
            inputs=question,
            outputs=[model_a_box, model_b_box, citations],
        )
        speak_button.click(_speak, inputs=[last_answer, last_language], outputs=audio_output)
        export_json_button.click(_export_json, inputs=chat_history, outputs=export_file)
        export_pdf_button.click(_export_pdf, inputs=chat_history, outputs=export_file)
        clear_button.click(
            lambda: ([], [], "", "", "English", "", "", None, None),
            outputs=[
                chatbot,
                chat_history,
                citations,
                last_answer,
                last_language,
                question,
                model_a_box,
                model_b_box,
                audio_output,
            ],
        )

    return tab
