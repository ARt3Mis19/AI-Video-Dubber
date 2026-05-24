"""
modules/transcription.py — Chinese speech → text (faster-whisper)
==================================================================
Why faster-whisper over openai-whisper?
  • 4× faster inference on the same hardware
  • C.2 backend with int8/float16 quantization
  • Built-in Silero VAD filter to skip non-speech
  • Word-level timestamps (needed for tight sync)
  • Same accuracy as openai-whisper large-v3

Model size vs quality tradeoff:
  tiny   → fast test, poor Chinese accuracy
  base   → decent speed, okay quality
  medium → good balance
  large-v3 → best quality, ~2.9GB VRAM, recommended for RTX 6000 Ada

For an RTX 6000 Ada (48GB VRAM) → always use distil-large-v3.
"""

from typing import List, TYPE_CHECKING
from modules.logger import setup_logger

if TYPE_CHECKING:
    from modules.pipeline import Segment

logger = setup_logger("transcription")


class Transcriber:
    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self._model = None
        logger.info(
            f"Transcriber configured | engine={config.get('engine')} "
            f"model={config.get('model')} device={device}"
        )

    def _load_model(self):
        if self._model is not None:
            return

        engine = self.config.get("engine", "faster-whisper")

        if engine == "faster-whisper":
            from faster_whisper import WhisperModel
            model_size = self.config.get("model", "distil-large-v3")
            compute_type = self.config.get("compute_type", "float16")
            if self.device == "cpu":
                compute_type = "int8"  # float16 not supported on CPU

            logger.info(f"Loading faster-whisper {model_size} ({compute_type}) on {self.device}...")
            self._model = WhisperModel(
              model_size,
              device=self.device,
              compute_type=compute_type,
              download_root=self.config.get("models_dir", "./models")
            )
            # GPU debug info
            logger.info(f"Using device: {self.device}")

            import torch
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            self._engine = "faster-whisper"

        elif engine == "whisper":
            import whisper
            model_size = self.config.get("model", "distil-large-v3")
            logger.info(f"Loading openai-whisper {model_size} on {self.device}...")
            self._model = whisper.load_model(model_size, device=self.device)
            self._engine = "whisper"

        else:
            raise ValueError(f"Unknown transcription engine: {engine}")

        logger.info("Transcription model loaded ✓")

    def transcribe(self, wav_path: str) -> List["Segment"]:
        """
        Transcribe a WAV file and return a list of Segment objects
        with Chinese text and timing information.
        """
        from modules.pipeline import Segment
        self._load_model()

        logger.info(f"Transcribing: {wav_path}")

        if self._engine == "faster-whisper":
            return self._transcribe_faster_whisper(wav_path)
        elif self._engine == "whisper":
            return self._transcribe_openai_whisper(wav_path)

    def _transcribe_faster_whisper(self, wav_path: str) -> List["Segment"]:
        from modules.pipeline import Segment

        vad_filter = self.config.get("vad_filter", True)
        beam_size = self.config.get("beam_size", 5)
        word_timestamps = self.config.get("word_timestamps", True)
        language = self.config.get("language", "zh")

        # VAD parameters — aggressively filter noise for cleaner segments
        vad_params = {
            "threshold": 0.5,
            "min_speech_duration_ms": 250,
            "max_speech_duration_s": 30,
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 400,
        }

        segments_iter, info = self._model.transcribe(
            wav_path,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters=vad_params if vad_filter else None,
            word_timestamps=word_timestamps,
            # Prevent hallucination on silent sections
            no_speech_threshold=0.6,
            # condition_on_previous_text helps with flow continuity
            condition_on_previous_text=True,
            # Compression ratio filter — removes garbage text
            compression_ratio_threshold=2.4,
        )

        logger.info(
            f"Detected language: {info.language} "
            f"(confidence: {info.language_probability:.2f})"
        )

        segments = []
        for i, seg in enumerate(segments_iter):
            text = seg.text.strip()
            if not text:
                continue

            # Collect word-level timestamps if available
            words = []
            if word_timestamps and seg.words:
                words = [
                    {"word": w.word, "start": w.start, "end": w.end, "prob": w.probability}
                    for w in seg.words
                ]

            segments.append(Segment(
                index=i,
                start=seg.start,
                end=seg.end,
                zh_text=text,
                words=words
            ))

        logger.info(f"Transcribed {len(segments)} segments")
        return segments

    def _transcribe_openai_whisper(self, wav_path: str) -> List["Segment"]:
        """Fallback for openai-whisper (slower but same accuracy)."""
        from modules.pipeline import Segment
        import whisper

        result = self._model.transcribe(
            wav_path,
            language="zh",
            word_timestamps=True,
            verbose=False
        )

        segments = []
        for i, seg in enumerate(result["segments"]):
            text = seg["text"].strip()
            if not text:
                continue
            words = []
            if "words" in seg:
                words = [
                    {"word": w["word"], "start": w["start"], "end": w["end"]}
                    for w in seg["words"]
                ]
            segments.append(Segment(
                index=i,
                start=seg["start"],
                end=seg["end"],
                zh_text=text,
                words=words
            ))

        logger.info(f"Transcribed {len(segments)} segments (openai-whisper)")
        return segments

    def unload(self):
        """Free VRAM after transcription is done (pipeline may need it for TTS)."""
        del self._model
        self._model = None
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("Transcription model unloaded, VRAM freed")
