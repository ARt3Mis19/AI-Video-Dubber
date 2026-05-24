"""
modules/sync.py — Time-stretching to synchronize TTS with original timing
=========================================================================
This is one of the most important stages for quality dubbing.

Problem:
  Chinese sentences are often shorter (fewer syllables per idea) than
  English translations. The TTS audio for the English text will often
  be LONGER than the original timestamp window allows.

Solution:
  1. Compare TTS audio duration vs available timestamp window
  2. If within ratio bounds → time-stretch with librosa or rubberband
  3. If too much stretch needed → split into sub-segments or allow overflow
  4. Trim trailing silence first to maximize available room

Why rubberband over librosa?
  rubberband (pyrubberband) does phase-vocoder stretching that
  maintains pitch and preserves formants, so stretched speech
  sounds natural. librosa is simpler but can sound metallic at
  high stretch ratios (>1.5x).

Stretch ratio guide:
  0.8 = speed up by 20% (slightly faster speech — barely noticeable)
  0.65 = max recommended speedup — starts sounding rushed
  1.2 = slow down by 20% — fine
  1.5 = slow down by 50% — perceptible, still okay
  2.0 = max recommended slowdown — starts sounding unnatural
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, TYPE_CHECKING

from modules.logger import setup_logger
from modules.audio_utils import trim_silence, get_audio_duration

if TYPE_CHECKING:
    from modules.pipeline import Segment
    from rich.progress import Progress

logger = setup_logger("sync")


class AudioSyncer:
    def __init__(self, config: dict):
        self.config = config
        self.max_stretch = config.get("max_stretch_ratio", 2.0)
        self.min_stretch = config.get("min_stretch_ratio", 0.65)
        self.trim_silence_first = config.get("trim_silence_first", True)
        self.silence_threshold = config.get("silence_threshold_db", -40)
        self.stretch_method = config.get("stretch_method", "rubberband")
        self.segment_gap_ms = config.get("segment_gap_ms", 80)

    def sync_segments(
        self,
        segments: List["Segment"],
        output_dir: Path,
        progress=None,
        task_id=None
    ) -> List["Segment"]:
        """
        Time-stretch each TTS segment to fit its original timestamp window.
        """
        for seg in segments:
            out_path = output_dir / f"seg_{seg.index:04d}_synced.wav"

            # Resume: skip if already synced
            if out_path.exists() and out_path.stat().st_size > 1000:
                seg.synced_tts_path = str(out_path)
                if progress and task_id is not None:
                    progress.advance(task_id, 1)
                continue

            if not seg.raw_tts_path or not Path(seg.raw_tts_path).exists():
                logger.warning(f"No raw TTS for segment {seg.index}, skipping sync")
                if progress and task_id is not None:
                    progress.advance(task_id, 1)
                continue

            try:
                self._sync_one(seg, str(out_path))
                seg.synced_tts_path = str(out_path)
            except Exception as e:
                logger.warning(f"Sync failed for segment {seg.index}: {e}")
                # Fallback: use raw TTS without stretching
                seg.synced_tts_path = seg.raw_tts_path

            if progress and task_id is not None:
                progress.advance(task_id, 1)

        return segments

    def _sync_one(self, seg: "Segment", output_path: str):
        """
        Sync one segment:
        1. Read TTS audio
        2. Trim silence (optional)
        3. Calculate stretch ratio
        4. Apply time-stretching
        5. Write synced audio
        """
        audio, sr = sf.read(seg.raw_tts_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Available window with a small gap subtracted
        gap_s = self.segment_gap_ms / 1000.0
        window_duration = max(seg.duration - gap_s, 0.1)

        # Trim trailing silence first to reduce TTS duration naturally
        if self.trim_silence_first:
            audio = trim_silence(audio, sr, self.silence_threshold)

        tts_duration = len(audio) / sr
        if tts_duration < 0.01:
            logger.warning(f"Seg {seg.index}: TTS audio too short ({tts_duration:.3f}s)")
            sf.write(output_path, audio, sr)
            return

        # Calculate ratio: < 1 = speed up, > 1 = slow down
        ratio = window_duration / tts_duration

        logger.debug(
            f"Seg {seg.index}: window={window_duration:.2f}s "
            f"tts={tts_duration:.2f}s ratio={ratio:.2f}"
        )

        # Clamp to safe bounds
        ratio = max(self.min_stretch, min(self.max_stretch, ratio))

        if abs(ratio - 1.0) < 0.05:
            # Close enough — no stretching needed
            sf.write(output_path, audio, sr)
            return

        # Apply time-stretching
        stretched = self._stretch(audio, sr, ratio)
        sf.write(output_path, stretched, sr)

    def _stretch(self, audio: np.ndarray, sr: int, ratio: float) -> np.ndarray:
        """
        Apply time-stretching.
        ratio > 1 → slower (stretch)
        ratio < 1 → faster (compress)
        """
        method = self.stretch_method

        if method == "rubberband":
            return self._stretch_rubberband(audio, sr, ratio)
        elif method == "librosa":
            return self._stretch_librosa(audio, sr, ratio)
        elif method == "sox":
            return self._stretch_sox(audio, sr, ratio)
        else:
            logger.warning(f"Unknown stretch method: {method}, falling back to librosa")
            return self._stretch_librosa(audio, sr, ratio)

    def _stretch_rubberband(self, audio: np.ndarray, sr: int, ratio: float) -> np.ndarray:
        """
        pyrubberband: highest quality time-stretching.
        Preserves formants (speech quality) across wide ratios.
        Install: pip install pyrubberband
        Requires: rubberband-cli (apt install rubberband-cli / brew install rubberband)
        """
        try:
            import pyrubberband as pyrb
            # time_stretch takes rate = 1/ratio in pyrubberband convention
            stretched = pyrb.time_stretch(audio, sr, ratio)
            return stretched.astype(np.float32)
        except ImportError:
            logger.warning("pyrubberband not installed, falling back to librosa")
            return self._stretch_librosa(audio, sr, ratio)
        except Exception as e:
            logger.warning(f"rubberband failed: {e}, falling back to librosa")
            return self._stretch_librosa(audio, sr, ratio)

    def _stretch_librosa(self, audio: np.ndarray, sr: int, ratio: float) -> np.ndarray:
        """
        librosa time-stretch: good quality, pure Python.
        Works well for ratios between 0.7 and 1.5.
        """
        import librosa
        # librosa.effects.time_stretch rate > 1 = faster, so we invert
        rate = 1.0 / ratio
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        return stretched.astype(np.float32)

    def _stretch_sox(self, audio: np.ndarray, sr: int, ratio: float) -> np.ndarray:
        """
        SoX tempo effect: alternative stretching with good quality.
        Requires: apt install sox / brew install sox
        """
        import subprocess
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            tmp_in_path = tmp_in.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            tmp_out_path = tmp_out.name

        try:
            sf.write(tmp_in_path, audio, sr)
            # SoX tempo: < 1 = slower, > 1 = faster (opposite of our ratio)
            sox_tempo = 1.0 / ratio
            subprocess.run([
                "sox", tmp_in_path, tmp_out_path,
                "tempo", "-s", f"{sox_tempo:.3f}"
            ], check=True, capture_output=True)
            stretched, _ = sf.read(tmp_out_path, dtype="float32")
            return stretched
        finally:
            os.unlink(tmp_in_path)
            os.unlink(tmp_out_path)
