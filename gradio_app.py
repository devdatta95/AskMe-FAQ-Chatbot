"""
Gradio UI wrapper for the AskMe-FAQ-Bot.
Run with:  python gradio_app.py
"""

from __future__ import annotations

import os
import time
import traceback
from typing import Any, Optional

import gradio as gr
import pandas as pd

from logger import setup_logging, get_logger
setup_logging()           # initialize handlers since you run this file directly
log = get_logger()

from config import EMBED_MODEL, GENERATE_MODEL, THRESHOLD, HYBRID_ALPHA, USE_SPELLCHECK, FALLBACK_PATH

# Import utility with clear error surfacing if it fails during import
try:
    from utility import (
        store,
        load_index_if_exists,
        build_index_from_df,
        load_base_csv,
        merge_and_rebuild,
        replace_and_rebuild,
        answer_query,
    )
except Exception as e:
    log.exception("Importing 'utility' failed: %s", e)
    raise

def _normalize_to_path(file_input: Any) -> Optional[str]:
    """Convert Gradio File output into an existing filesystem path."""
    try:
        if isinstance(file_input, str):
            return file_input if (file_input and os.path.exists(file_input)) else None
        if isinstance(file_input, dict):
            for key in ("path", "name"):
                p = file_input.get(key)
                if p and os.path.exists(p):
                    return p
        p = getattr(file_input, "name", None)
        if p and os.path.exists(p):
            return p
    except Exception as e:
        log.exception("Failed to normalize file input to path: %s", e)
    return None

def _stats_text() -> str:
    """Return a short Markdown summary of FAISS index status."""
    try:
        if store.index is not None and store.meta is not None:
            return f"**Index status:** d={store.index.d}, items={store.index.ntotal}"
        return "**Index status:** no index loaded"
    except Exception as e:
        log.exception("Failed to build stats text: %s", e)
        return "**Index status:** unavailable (see logs)"

# Prefer load → then build if needed
try:
    load_index_if_exists()
    if store.index is None or store.meta is None:
        base = load_base_csv()
        if base is not None and not base.empty:
            log.info("[Startup] No on-disk index. Building from base CSV (rows=%d)…", len(base))
            build_index_from_df(base)
        else:
            log.warning("[Startup] No index on disk and no base CSV found.")
except Exception as e:
    log.exception("Startup indexing/load failed: %s", e)


def ui_app() -> gr.Blocks:
    """Create and return the Gradio Blocks application."""
    try:
        base = load_base_csv()
        if base is not None and (store.index is None or store.meta is None):
            log.info("[Startup] Base CSV detected (rows=%d). Building initial index…", len(base))
            build_index_from_df(base)
        else:
            load_index_if_exists()
    except Exception as e:
        log.exception("Startup indexing/load failed: %s", e)

    with gr.Blocks(title="AskMe FAQ BOT") as demo:
        gr.Markdown("## FAQ Chatbot")

        # ---------- Chat ----------
        with gr.Tab("Chatbot Interface"):
            chat = gr.Chatbot(type="messages")
            inp = gr.Textbox(label="Ask a question", placeholder="Type your question…")
            send = gr.Button("Send")

            def on_send(history: list[dict] | None, q: str) -> tuple[list[dict], str]:
                t0 = time.perf_counter()
                if not q:
                    log.debug("Empty question submitted; ignoring.")
                    return history or [], ""
                try:
                    log.info("Chat query received: '%s'", (q[:120] + "…") if len(q) > 120 else q)
                    a = answer_query(q)
                    log.info("Chat answer produced (len=%d chars)", len(a))
                except Exception as e:
                    log.exception("Error in on_send for query='%s': %s", q, e)
                    a = "Sorry, something went wrong while processing your question."
                log.info("Chat turn latency: %.1f ms", (time.perf_counter() - t0) * 1000.0)
                history = (history or []) + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                return history, ""

            send.click(on_send, [chat, inp], [chat, inp])
            inp.submit(on_send, [chat, inp], [chat, inp])

        # ---------- Model Management ----------
        with gr.Tab("Model Management"):
            gr.Markdown("Upload a CSV with columns: **question_id, question, answer**")
            up = gr.File(label="Upload CSV", file_types=[".csv"], type="filepath", file_count="single")
            mode = gr.Radio(["Retrain (merge with base)", "Train New (ignore base)"], value="Retrain (merge with base)")
            train_btn = gr.Button("Run Training", variant="primary")
            out = gr.Markdown()
            index_stats = gr.Markdown("**Index status:** (will appear after training)")

            def train_stream(file_input: Any, choice: str, progress=gr.Progress(track_tqdm=False)):
                t0 = time.perf_counter()
                try:
                    log.info("[Train] Request received. Mode='%s'", choice)
                    progress(0.02, desc="Validating input…")
                    path = _normalize_to_path(file_input)
                    log.debug("[Train] Normalized path: %s", path)

                    if not path:
                        msg = "❗ Please upload a CSV first."
                        log.warning("[Train] %s", msg); yield msg; return
                    if not os.path.exists(path):
                        msg = f"❗ File path not found: `{path}`"
                        log.warning("[Train] %s", msg); yield msg; return

                    try:
                        df = pd.read_csv(path)
                        log.info("[Train] CSV loaded: rows=%d, cols=%d (%s)", df.shape[0], df.shape[1], os.path.basename(path))
                    except Exception as read_err:
                        log.exception("[Train] Failed to read CSV '%s': %s", path, read_err)
                        yield f"❗ Could not read the CSV: `{read_err}`"; return

                    df.columns = [c.strip().lower() for c in df.columns]
                    req = {"question_id", "question", "answer"}
                    if not req.issubset(set(df.columns)):
                        msg = f"❗ CSV must include columns: {req}. Received: {set(df.columns)}"
                        log.warning("[Train] %s", msg); yield msg; return

                    yield "📦 CSV loaded. Preparing data…"
                    progress(0.15, desc="Preparing data…")

                    if choice.startswith("Retrain"):
                        yield "🔁 Merging with existing base…"
                        progress(0.30, desc="Merging with base…")
                        log.info("[Train] Merging with base + rebuilding index…")
                        merge_and_rebuild(df)
                    else:
                        yield "🧹 Replacing base with uploaded data…"
                        progress(0.30, desc="Replacing base…")
                        log.info("[Train] Replacing base + rebuilding index…")
                        replace_and_rebuild(df)

                    progress(0.95, desc="Finalizing…")
                    yield "✅ Training complete. Index rebuilt."
                    progress(1.0, desc="Done")
                    log.info("[Train] Completed successfully in %.1f ms.", (time.perf_counter() - t0) * 1000.0)

                except Exception as e:
                    log.error("[Train] Exception during training: %s", e)
                    log.debug("Traceback:\n%s", traceback.format_exc())
                    yield f"❗ Training failed: `{e}`"

            def refresh_stats() -> str:
                s = _stats_text()
                log.info("[UI] Index stats refreshed -> %s", s.replace("**", ""))
                return s

            train_btn.click(train_stream, [up, mode], [out]).then(refresh_stats, inputs=None, outputs=index_stats)

            gr.Markdown("### Fallbacks")
            dl = gr.File(label="Download fallback.csv", interactive=False)

            def prep_dl() -> Optional[str]:
                exists = os.path.exists(FALLBACK_PATH)
                log.info("[UI] Refresh fallback link requested. exists=%s", exists)
                return FALLBACK_PATH if exists else None

            gr.Button("Refresh fallback link").click(prep_dl, [], [dl])

        gr.Markdown(
            f"**Config** — Embed: `{EMBED_MODEL}`, Generate: `{GENERATE_MODEL}`, "
            f"Threshold: `{THRESHOLD}`, Hybrid α: `{HYBRID_ALPHA}`, Spellcheck: `{USE_SPELLCHECK}`"
        )

    return demo

if __name__ == "__main__":
    log.info(
        "Launching FAQ Bot UI | Embed=%s | Generate=%s | TH=%.2f | ALPHA=%.2f | Spell=%s",
        EMBED_MODEL, GENERATE_MODEL, THRESHOLD, HYBRID_ALPHA, USE_SPELLCHECK
    )
    ui_app().queue().launch(debug=True, share=True)
