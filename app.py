import os
import threading

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from rag.loader import load_pdf
from rag.vector_store import add_chunks, has_source
from ui.about_tab import build_tab as build_about_tab
from ui.analysis_tab import build_tab as build_analysis_tab
from ui.chat_tab import build_tab as build_chat_tab
from ui.compare_tab import build_tab as build_compare_tab
from ui.map_tab import build_tab as build_map_tab
from ui.stats_tab import build_tab as build_stats_tab
from ui.summary_tab import build_tab as build_summary_tab
from ui.timeline_tab import build_tab as build_timeline_tab
from ui.upload_tab import build_tab as build_upload_tab
from ui.wordcloud_tab import build_tab as build_wordcloud_tab

DOCS_FOLDER = "docs/"

with open(os.path.join(os.path.dirname(__file__), "ui", "theme.css"), "r", encoding="utf-8") as f:
    CUSTOM_CSS = f.read()


def startup() -> None:
    os.makedirs(DOCS_FOLDER, exist_ok=True)
    pdf_files = sorted(f for f in os.listdir(DOCS_FOLDER) if f.lower().endswith(".pdf"))
    newly_loaded = 0
    for pdf_file in pdf_files:
        if has_source(pdf_file):
            continue
        chunks = load_pdf(os.path.join(DOCS_FOLDER, pdf_file))
        add_chunks(chunks)
        newly_loaded += 1
    print(f"Loaded {newly_loaded} new document(s); {len(pdf_files)} PDF(s) in {DOCS_FOLDER}.")


def _startup_worker() -> None:
    try:
        startup()
    except Exception as exc:
        print(f"Startup indexing failed: {exc}")


chat_tab = build_chat_tab()
analysis_tab = build_analysis_tab()
compare_tab = build_compare_tab()
summary_tab = build_summary_tab()
map_tab = build_map_tab()
timeline_tab = build_timeline_tab()
wordcloud_tab = build_wordcloud_tab()
stats_tab = build_stats_tab()
upload_tab = build_upload_tab()
about_tab = build_about_tab()

with gr.Blocks(
    css=CUSTOM_CSS,
    theme=gr.themes.Base(
        primary_hue="green",
        secondary_hue="gray",
        neutral_hue="slate",
        font=["Inter", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="white",
        body_text_color="#1f2937",
        background_fill_primary="#ffffff",
        background_fill_secondary="#f9fafb",
        border_color_accent="#007A3D",
        color_accent="#007A3D",
        button_primary_background_fill="#007A3D",
        button_primary_background_fill_hover="#006633",
        button_primary_text_color="white",
        button_secondary_background_fill="#f3f4f6",
        button_secondary_background_fill_hover="#e5e7eb",
        button_secondary_text_color="#374151",
        input_background_fill="#ffffff",
        input_border_color="#d1d5db",
        input_border_color_focus="#007A3D",
        block_background_fill="#ffffff",
        block_border_color="#e5e7eb",
        block_label_background_fill="#f9fafb",
        block_label_text_color="#374151",
        table_border_color="#e5e7eb",
        table_even_background_fill="#f9fafb",
        table_odd_background_fill="#ffffff",
        table_row_focus="#007A3D",
    )
) as demo:
    gr.HTML(
        """
        <div style="text-align: center; padding: 28px 20px; margin-bottom: 16px; 
                    background: linear-gradient(135deg, #ffffff 0%, #f0fdf4 100%);
                    border-bottom: 3px solid #007A3D; border-radius: 12px;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.08);">
            <h1 style="margin: 0 0 8px 0; font-size: 1.9rem; font-weight: 700; 
                       color: #111827; letter-spacing: -0.5px;">
                AI for Palestine Smart Library
            </h1>
            <p style="margin: 0 0 12px 0; font-size: 1rem; color: #4b5563; font-weight: 400;">
                RAG-powered bilingual chatbot for the Palestinian cause — 15 official documents
            </p>
            <span style="display: inline-block; padding: 6px 16px; background: #ecfdf5;
                        color: #007A3D; border: 1px solid #a7f3d0; border-radius: 20px;
                        font-size: 0.8rem; font-weight: 500;">
                Anti-hallucination · English/Arabic · Cited answers only
            </span>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("💬 Smart Chat"):
            chat_tab.render()
        with gr.Tab("🔍 Discourse Analysis"):
            analysis_tab.render()
        with gr.Tab("⚖️ Compare"):
            compare_tab.render()
        with gr.Tab("📄 Summary"):
            summary_tab.render()
        with gr.Tab("🗺️ Crisis Map"):
            map_tab.render()
        with gr.Tab("📅 Timeline"):
            timeline_tab.render()
        with gr.Tab("☁️ Word Cloud"):
            wordcloud_tab.render()
        with gr.Tab("📊 Statistics"):
            stats_tab.render()
        with gr.Tab("📤 Upload PDF"):
            upload_tab.render()
        with gr.Tab("ℹ️ About"):
            about_tab.render()

if __name__ == "__main__":
    print("Starting background indexing for documents...")
    threading.Thread(target=_startup_worker, daemon=True).start()
    demo.launch()
