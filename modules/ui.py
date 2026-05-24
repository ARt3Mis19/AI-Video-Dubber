"""
modules/ui.py — Gradio Web Interface
=====================================
Simple but functional web UI for the dubbing pipeline.
Allows folder selection, model configuration, and real-time
progress display without touching the command line.

Access at http://localhost:7860 after launch.
"""

import gradio as gr
import threading
import queue
import sys
from pathlib import Path
from modules.config import load_config, save_default_config
from modules.logger import setup_logger

logger = setup_logger("ui")

# Thread-safe queue for streaming log output to Gradio
_log_queue: queue.Queue = queue.Queue()


class _QueueLogger:
    """Redirect print/log output to the Gradio UI."""
    def write(self, msg: str):
        if msg.strip():
            _log_queue.put(msg)
    def flush(self):
        pass


def launch_ui():
    """Build and launch the Gradio interface."""

    # ── State ────────────────────────────────────────────────────────────────
    _processing = threading.Event()
    _stop_flag = threading.Event()

    # ── Processing thread ────────────────────────────────────────────────────
    def run_pipeline_thread(
        input_folder, output_folder,
        translation_model, tts_engine, voice,
        whisper_model, bilingual, resume,
        log_box
    ):
        if _processing.is_set():
            return "Already processing. Stop the current job first.", log_box

        _stop_flag.clear()
        _processing.set()
        logs = []

        def emit(msg: str):
            logs.append(msg)

        try:
            config = load_config("./config.yaml")
            config["translation"]["model"] = translation_model
            config["tts"]["engine"] = tts_engine
            config["tts"]["voice"] = voice
            config["transcription"]["model"] = whisper_model
            config["output"]["bilingual_subtitles"] = bilingual
            config["system"]["resume"] = resume

            from modules.pipeline import Pipeline
            video_extensions = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".ts"}
            input_path = Path(input_folder)
            output_path = Path(output_folder)
            output_path.mkdir(parents=True, exist_ok=True)

            videos = [f for f in input_path.iterdir()
                      if f.suffix.lower() in video_extensions]

            if not videos:
                emit(f"❌ No video files found in: {input_folder}")
                return "\n".join(logs)

            emit(f"✅ Found {len(videos)} video(s)")
            pipeline = Pipeline(config)

            for i, video in enumerate(videos):
                if _stop_flag.is_set():
                    emit("⚠ Stopped by user")
                    break
                emit(f"\n▶ Processing {i+1}/{len(videos)}: {video.name}")
                meta = pipeline.run_single(video, output_path)
                emit(f"{'✅' if meta.status == 'done' else '❌'} {meta.video_name} — {meta.status}")
                if meta.error:
                    emit(f"   Error: {meta.error}")

            emit("\n🎬 Batch complete")

        except Exception as e:
            emit(f"❌ Fatal error: {e}")
            logger.exception(e)
        finally:
            _processing.clear()

        return "\n".join(logs)

    def stop_processing():
        _stop_flag.set()
        return "⚠ Stop signal sent — current video will finish before stopping."

    def save_config_from_ui(
        translation_model, tts_engine, voice, whisper_model, bilingual
    ):
        """Save current UI settings to config.yaml."""
        config = load_config("./config.yaml")
        config["translation"]["model"] = translation_model
        config["tts"]["engine"] = tts_engine
        config["tts"]["voice"] = voice
        config["transcription"]["model"] = whisper_model
        config["output"]["bilingual_subtitles"] = bilingual
        import yaml
        with open("config.yaml", "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        return "✅ Config saved to config.yaml"

    # ── Layout ───────────────────────────────────────────────────────────────
    with gr.Blocks(
        title="🎬 BiliBili AI Dubber",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css="""
            .title { font-size: 2rem; font-weight: bold; text-align: center; }
            .subtitle { text-align: center; color: #666; margin-bottom: 1rem; }
            #log_box textarea { font-family: monospace; font-size: 12px; }
        """
    ) as demo:

        gr.HTML("""
            <div class="title">🎬 BiliBili AI Dubber</div>
            <div class="subtitle">
                Chinese Speech → Natural English Audio | Local GPU Pipeline
            </div>
        """)

        with gr.Row():
            # ── Left column: inputs ──────────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 📁 Folders")
                input_folder = gr.Textbox(
                    label="Input Folder (contains .mp4/.mkv videos)",
                    value="./input",
                    placeholder="./input"
                )
                output_folder = gr.Textbox(
                    label="Output Folder",
                    value="./output",
                    placeholder="./output"
                )

                gr.Markdown("### 🧠 Models")
                translation_model = gr.Dropdown(
                    label="Translation Model",
                    choices=["nllb", "seamless", "marian", "llm"],
                    value="nllb",
                    info="nllb=best balance | seamless=highest quality | llm=natural phrasing (needs Ollama)"
                )
                whisper_model = gr.Dropdown(
                    label="Whisper Model (transcription)",
                    choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                    value="large-v3",
                    info="large-v3 recommended for RTX 6000 Ada"
                )

                gr.Markdown("### 🔊 Voice")
                tts_engine = gr.Dropdown(
                    label="TTS Engine",
                    choices=["edge-tts", "xtts", "kokoro", "fish-speech", "gtts"],
                    value="edge-tts",
                    info="edge-tts=free/online | xtts=best local | kokoro=fast local"
                )
                voice = gr.Dropdown(
                    label="Voice",
                    choices=[
                        "en-US-JennyNeural",
                        "en-US-EricNeural",
                        "en-US-AriaNeural",
                        "en-GB-SoniaNeural",
                        "en-GB-RyanNeural",
                        "en-AU-NatashaNeural",
                    ],
                    value="en-US-JennyNeural",
                    allow_custom_value=True,
                    info="For edge-tts. XTTS voice set via xtts_speaker_wav in config.yaml"
                )

                gr.Markdown("### ⚙ Options")
                bilingual = gr.Checkbox(label="Generate bilingual subtitles (Chinese + English)", value=False)
                resume = gr.Checkbox(label="Resume interrupted jobs (skip completed videos)", value=True)

            # ── Right column: controls + log ─────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 🚀 Run")
                with gr.Row():
                    run_btn = gr.Button("▶ Start Processing", variant="primary", scale=3)
                    stop_btn = gr.Button("⏹ Stop", variant="stop", scale=1)

                save_btn = gr.Button("💾 Save settings to config.yaml")
                save_status = gr.Textbox(label="", interactive=False, max_lines=1)

                gr.Markdown("### 📋 Log")
                log_output = gr.Textbox(
                    label="Pipeline output",
                    lines=20,
                    max_lines=40,
                    interactive=False,
                    elem_id="log_box"
                )

        # ── Events ───────────────────────────────────────────────────────────
        run_btn.click(
            fn=run_pipeline_thread,
            inputs=[
                input_folder, output_folder,
                translation_model, tts_engine, voice,
                whisper_model, bilingual, resume,
                log_output
            ],
            outputs=log_output
        )
        stop_btn.click(fn=stop_processing, outputs=log_output)
        save_btn.click(
            fn=save_config_from_ui,
            inputs=[translation_model, tts_engine, voice, whisper_model, bilingual],
            outputs=save_status
        )

        gr.Markdown("""
        ---
        **Quick start:**
        1. Put your `.mp4` / `.mkv` Bilibili videos in the **Input Folder**
        2. Choose your models (start with defaults)
        3. Click **▶ Start Processing**

        **Output per video:**
        - `*_dubbed.mp4` — final video with English audio
        - `*_en.srt` — English subtitles
        - `*_bilingual.srt` — Chinese + English (if enabled)
        """)

    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    launch_ui()
