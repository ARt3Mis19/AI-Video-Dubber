"""
modules/tts.py — Text-to-Speech synthesis
==========================================
Multiple TTS backends, ranked by naturalness:

1. XTTS-v2 (Coqui TTS) — BEST LOCAL QUALITY
   → Deep-learning TTS with voice cloning
   → Can clone a speaker from 6 seconds of reference audio
   → Natural prosody, emotional range
   → ~3GB VRAM, runs well on RTX 6000 Ada

2. Edge-TTS (Microsoft, free, online)
   → Production-quality neural TTS via Azure
   → Many voices: Jenny, Aria, Eric, etc.
   → No VRAM needed, but requires internet
   → Best starting point for testing

3. Kokoro TTS (Hexgrad/Kokoro-82M)
   → Fast, local, very natural for English
   → Only 82M params, minimal VRAM
   → Multiple style presets

4. Fish Speech
   → Excellent voice cloning model
   → Good emotional range
   → Slightly complex setup

5. gTTS (Google, fallback)
   → Simple, low quality
   → Use only as last resort

Speaker diarization + voice cloning:
   If diarization detects multiple speakers, XTTS-v2 can clone
   each speaker from the original audio and use a different
   English voice for each — maintaining speaker identity.
"""

import asyncio
import os
import tempfile
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from modules.logger import setup_logger
from modules.audio_utils import get_audio_duration

if TYPE_CHECKING:
    from modules.pipeline import Segment
    from rich.progress import Progress

logger = setup_logger("tts")


class TTSEngine:
    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self._engine = config.get("engine", "edge-tts")
        self._tts_model = None
        logger.info(f"TTS engine: {self._engine} | device={device}")

    def synthesize_segments(
        self,
        segments: List["Segment"],
        output_dir: Path,
        progress=None,
        task_id=None
    ) -> List["Segment"]:
        """
        Generate TTS audio for each segment.
        Skips segments that already have a raw_tts_path pointing to an existing file.
        """
        for seg in segments:
            out_path = output_dir / f"seg_{seg.index:04d}.wav"

            # Resume: skip if already synthesized
            if out_path.exists() and out_path.stat().st_size > 1000:
                seg.raw_tts_path = str(out_path)
                if progress and task_id is not None:
                    progress.advance(task_id, 1)
                continue

            try:
                self._synthesize_one(seg.en_text, str(out_path))
                seg.raw_tts_path = str(out_path)
            except Exception as e:
                logger.warning(f"TTS failed for segment {seg.index}: {e}")
                seg.raw_tts_path = ""

            if progress and task_id is not None:
                progress.advance(task_id, 1)

        return segments

    def _synthesize_one(self, text: str, output_path: str):
        """Route to the appropriate TTS backend."""
        if not text or not text.strip():
            logger.warning(f"Empty text for TTS, skipping: {output_path}")
            return

        engine = self._engine
        if engine == "edge-tts":
            self._synthesize_edge_tts(text, output_path)
        elif engine == "xtts":
            self._synthesize_xtts(text, output_path)
        elif engine == "kokoro":
            self._synthesize_kokoro(text, output_path)
        elif engine == "fish-speech":
            self._synthesize_fish_speech(text, output_path)
        elif engine == "gtts":
            self._synthesize_gtts(text, output_path)
        else:
            raise ValueError(f"Unknown TTS engine: {engine}")

    # ── Edge-TTS ──────────────────────────────────────────────────────────────

    def _synthesize_edge_tts(self, text: str, output_path: str):
        """
        Microsoft Edge TTS — free, online, ~30ms latency.
        Voices: en-US-JennyNeural (warm female)
                en-US-EricNeural  (warm male)
                en-US-AriaNeural  (newsreader style)
                en-GB-SoniaNeural (British female)
        """
        import edge_tts
        import subprocess

        voice = self.config.get("voice", "en-US-JennyNeural")

        # Edge-TTS outputs MP3, we need WAV — convert with FFmpeg
        tmp_mp3 = output_path.replace(".wav", "_tmp.mp3")

        async def _run():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(tmp_mp3)

        asyncio.run(_run())

        # Convert MP3 → WAV
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_mp3,
            "-ar", "24000", "-ac", "1",
            output_path
        ], capture_output=True, check=True)
        os.remove(tmp_mp3)

    # ── XTTS-v2 ───────────────────────────────────────────────────────────────

    def _synthesize_xtts(self, text: str, output_path: str):
        """
        Coqui XTTS-v2: best local quality with optional voice cloning.
        If xtts_speaker_wav is set, it will clone that speaker's voice.
        """
        if self._tts_model is None:
            from TTS.api import TTS
            model_name = self.config.get(
                "xtts_model", "tts_models/multilingual/multi-dataset/xtts_v2"
            )
            logger.info(f"Loading XTTS-v2 model: {model_name}...")
            self._tts_model = TTS(model_name).to(self.device)
            logger.info("XTTS-v2 loaded ✓")

        speaker_wav = self.config.get("xtts_speaker_wav")

        if speaker_wav and Path(speaker_wav).exists():
            # Voice cloning mode
            self._tts_model.tts_to_file(
                text=text,
                speaker_wav=speaker_wav,
                language="en",
                file_path=output_path,
            )
        else:
            # Use built-in speaker (first available)
            speakers = self._tts_model.speakers
            speaker = speakers[0] if speakers else None
            self._tts_model.tts_to_file(
                text=text,
                speaker=speaker,
                language="en",
                file_path=output_path,
            )

    # ── Kokoro TTS ────────────────────────────────────────────────────────────

    def _synthesize_kokoro(self, text: str, output_path: str):
        """
        Kokoro 82M: fast, local, great quality.
        Voices: af_sarah, af_bella, am_michael, bf_emma, bm_george, etc.
        """
        if self._tts_model is None:
            from kokoro import KPipeline
            voice = self.config.get("kokoro_voice", "af_sarah")
            logger.info(f"Loading Kokoro TTS (voice: {voice})...")
            self._tts_model = KPipeline(lang_code="a")  # 'a' = American English
            self._kokoro_voice = voice
            logger.info("Kokoro TTS loaded ✓")

        import soundfile as sf
        import numpy as np

        voice = getattr(self, "_kokoro_voice", "af_sarah")
        generator = self._tts_model(text, voice=voice)

        audio_chunks = []
        for _, _, audio in generator:
            audio_chunks.append(audio)

        if audio_chunks:
            combined = np.concatenate(audio_chunks)
            sf.write(output_path, combined, 24000)
        else:
            logger.warning(f"Kokoro produced no audio for: {text[:50]}")

    # ── Fish Speech ───────────────────────────────────────────────────────────

    def _synthesize_fish_speech(self, text: str, output_path: str):
        """
        Fish Speech: strong voice cloning, good emotional range.
        Requires fish-speech installed separately (see README).
        """
        import subprocess

        model_dir = self.config.get("fish_model_dir", "./models/fish-speech")
        ref_audio = self.config.get("xtts_speaker_wav", "")  # reuse same ref audio setting

        cmd = [
            "python", "-m", "fish_speech.inference",
            "--text", text,
            "--output", output_path,
        ]
        if ref_audio and Path(ref_audio).exists():
            cmd += ["--reference-audio", ref_audio]

        result = subprocess.run(cmd, capture_output=True, text=True, cwd=model_dir)
        if result.returncode != 0:
            raise RuntimeError(f"Fish Speech failed: {result.stderr[:300]}")

    # ── gTTS (fallback) ───────────────────────────────────────────────────────

    def _synthesize_gtts(self, text: str, output_path: str):
        """Google Text-to-Speech — simple fallback, robotic quality."""
        from gtts import gTTS
        import subprocess

        tmp_mp3 = output_path.replace(".wav", "_tmp.mp3")
        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(tmp_mp3)

        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_mp3,
            "-ar", "24000", "-ac", "1", output_path
        ], capture_output=True, check=True)
        os.remove(tmp_mp3)

    def unload(self):
        """Free VRAM after TTS synthesis is complete."""
        del self._tts_model
        self._tts_model = None
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("TTS model unloaded, VRAM freed")
