"""
BiliBili AI Dubber - Main Entry Point
======================================
Orchestrates the complete pipeline:
  1. Audio extraction (FFmpeg)
  2. Speech transcription (faster-whisper)
  3. Chinese → English translation (NLLB / SeamlessM4T / LLM)
  4. English TTS generation (XTTS-v2 / Edge-TTS / Kokoro)
  5. Audio synchronization & time-stretching (rubberband / librosa)
  6. Video rendering with dubbed audio (FFmpeg)

Usage:
  python main.py --input ./input --output ./output
  python main.py --input ./input --output ./output --ui   (launches Gradio)
"""

import argparse
import sys
import os
from pathlib import Path
from modules.pipeline import Pipeline
from modules.config import load_config
from modules.logger import setup_logger

logger = setup_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="🎬 BiliBili AI Dubber — Chinese speech → Natural English audio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a folder of videos with default settings
  python main.py --input ./input --output ./output

  # Use specific translation model and voice
  python main.py --input ./input --output ./output \\
      --translation-model nllb --tts-engine edge-tts --voice en-US-JennyNeural

  # Launch Gradio web UI
  python main.py --ui

  # Resume interrupted batch
  python main.py --input ./input --output ./output --resume
        """
    )
    parser.add_argument("--input", "-i", type=str, default="./input",
                        help="Folder containing input videos (default: ./input)")
    parser.add_argument("--output", "-o", type=str, default="./output",
                        help="Folder for output files (default: ./output)")
    parser.add_argument("--config", "-c", type=str, default="./config.yaml",
                        help="Config file path (default: ./config.yaml)")
    parser.add_argument("--translation-model", type=str,
                        choices=["nllb", "seamless", "marian", "opus-mt", "llm"],
                        help="Override translation model from config")
    parser.add_argument("--tts-engine", type=str,
                        choices=["xtts", "edge-tts", "kokoro", "fish-speech", "gtts"],
                        help="Override TTS engine from config")
    parser.add_argument("--voice", type=str,
                        help="Override voice name/ID from config")
    parser.add_argument("--whisper-model", type=str,
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                        help="Override Whisper model size from config")
    parser.add_argument("--bilingual", action="store_true",
                        help="Generate bilingual subtitles (Chinese + English)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted processing, skip completed videos")
    parser.add_argument("--ui", action="store_true",
                        help="Launch Gradio web UI instead of CLI processing")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1, GPU usually = 1)")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu", "auto"],
                        default="auto", help="Force device (default: auto-detect)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be processed without running")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Launch Gradio UI if requested ───────────────────────────────────────
    if args.ui:
        logger.info("Launching Gradio web UI...")
        from modules.ui import launch_ui
        launch_ui()
        return

    # ── Load config & apply CLI overrides ───────────────────────────────────
    config = load_config(args.config)
    if args.translation_model:
        config["translation"]["model"] = args.translation_model
    if args.tts_engine:
        config["tts"]["engine"] = args.tts_engine
    if args.voice:
        config["tts"]["voice"] = args.voice
    if args.whisper_model:
        config["transcription"]["model"] = args.whisper_model
    if args.bilingual:
        config["output"]["bilingual_subtitles"] = True
    if args.device != "auto":
        config["system"]["device"] = args.device
    config["system"]["resume"] = args.resume

    # ── Validate input folder ────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input folder not found: {input_path}")
        sys.exit(1)

    video_extensions = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".ts"}
    videos = [f for f in input_path.iterdir() if f.suffix.lower() in video_extensions]

    if not videos:
        logger.error(f"No video files found in: {input_path}")
        sys.exit(1)

    logger.info(f"Found {len(videos)} video(s) to process")

    if args.dry_run:
        for v in videos:
            print(f"  Would process: {v.name}")
        return

    # ── Run pipeline ─────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    pipeline = Pipeline(config)
    pipeline.run_batch(videos, output_path)


if __name__ == "__main__":
    main()
