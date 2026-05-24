"""
modules/config.py — Configuration management
=============================================
Loads config.yaml and fills in sensible defaults.
All pipeline parameters are centralized here so you
can tune the entire system from one place.
"""

import yaml
from pathlib import Path
from modules.logger import setup_logger

logger = setup_logger("config")


DEFAULT_CONFIG = {
    "system": {
        "device": "auto",          # auto | cuda | cpu
        "resume": True,            # skip already-processed videos
        "log_level": "INFO",
        "cache_dir": "./cache",
        "models_dir": "./models",
    },
    "transcription": {
        "engine": "faster-whisper",   # faster-whisper | whisper
        "model": "distil-large-v3",          # tiny | base | small | medium | large-v2 | large-v3
        "language": "zh",             # force Chinese
        "beam_size": 5,
        "vad_filter": True,           # use built-in Silero VAD
        "word_timestamps": True,      # needed for tight sync
        "compute_type": "float16",    # float16 (GPU) | int8 (CPU)
        "batch_size": 16,
    },
    "translation": {
        "model": "nllb",              # nllb | seamless | marian | llm
        # NLLB-200 settings (recommended: best quality/speed balance)
        "nllb_model": "facebook/nllb-200-distilled-1.3B",
        # SeamlessM4T (highest quality, needs more VRAM)
        "seamless_model": "facebook/seamless-m4t-v2-large",
        # MarianMT (fastest, lower quality)
        "marian_model": "Helsinki-NLP/opus-mt-zh-en",
        # LLM translation (best quality, needs Ollama or API)
        "llm_model": "qwen2.5:7b",    # Ollama model name
        "llm_api": "http://localhost:11434",
        "batch_size": 32,
        "max_length": 512,
        "source_lang": "zho_Hans",    # NLLB language code for Simplified Chinese
        "target_lang": "eng_Latn",    # NLLB language code for English
    },
    "tts": {
        "engine": "edge-tts",         # xtts | edge-tts | kokoro | fish-speech | gtts
        # Edge-TTS (free, online, very natural — good starting point)
        "voice": "en-US-JennyNeural",
        # XTTS-v2 settings (best local quality)
        "xtts_model": "tts_models/multilingual/multi-dataset/xtts_v2",
        "xtts_speaker_wav": None,     # path to reference audio for cloning
        # Kokoro TTS (fast local, good quality)
        "kokoro_voice": "af_sarah",
        # Fish Speech settings
        "fish_model_dir": "./models/fish-speech",
        "sample_rate": 24000,
        "speed": 1.0,
    },
    "sync": {
        # Time-stretching to fit translated audio into original timestamp window
        "stretch_method": "rubberband",   # rubberband | librosa | sox
        "max_stretch_ratio": 2.0,         # max slowdown factor (>1 = slower)
        "min_stretch_ratio": 0.65,        # max speedup factor (<1 = faster)
        # If translation is too long, trim trailing silence first before compressing
        "trim_silence_first": True,
        "silence_threshold_db": -40,
        # Add small gap between segments to avoid blending
        "segment_gap_ms": 80,
    },
    "audio": {
        "sample_rate": 44100,
        "channels": 2,
        "original_audio_volume": 0,   # keep faint original (0 = fully muted)
        "dubbed_audio_volume": 1.0,
        "normalize": True,
        "noise_reduction": False,        # slower, set True for noisy sources
    },
    "output": {
        "subtitles": True,
        "bilingual_subtitles": False,
        "video_codec": "libx264",
        "video_crf": 18,               # 0=lossless, 23=default, 18=high quality
        "audio_codec": "aac",
        "audio_bitrate": "192k",
        "subtitle_font": "Arial",
        "subtitle_font_size": 22,
        "subtitle_primary_color": "&H00FFFFFF",  # white
        "subtitle_outline_color": "&H00000000",  # black
    },
}


def load_config(config_path: str = "./config.yaml") -> dict:
    """
    Load config.yaml if it exists, then merge with defaults.
    CLI overrides are applied by main.py after this returns.
    """
    config = _deep_copy(DEFAULT_CONFIG)

    path = Path(config_path)
    if path.exists():
        logger.info(f"Loading config from: {path}")
        with open(path) as f:
            user_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, user_config)
    else:
        logger.info(f"No config.yaml found at {path}, using defaults")

    return config


def save_default_config(output_path: str = "./config.yaml"):
    """Write default config.yaml so user can customize it."""
    with open(output_path, "w") as f:
        yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Default config written to: {output_path}")


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base without clobbering nested keys."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _deep_copy(obj):
    """Simple deep copy for nested dicts/lists of primitives."""
    if isinstance(obj, dict):
        return {k: _deep_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy(v) for v in obj]
    return obj
