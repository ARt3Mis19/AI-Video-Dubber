"""
modules/audio_utils.py — FFmpeg-based audio helpers
====================================================
- extract_audio(): rips audio from any video format → 16kHz mono WAV
  (Whisper works best with 16kHz mono)
- mix_dubbed_audio(): assembles per-segment dubbed clips into one
  full-length WAV, optionally blending the original at low volume
  so natural ambience is preserved.
"""

import subprocess
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, TYPE_CHECKING

from modules.logger import setup_logger

if TYPE_CHECKING:
    from modules.pipeline import Segment

logger = setup_logger("audio_utils")


def extract_audio(video_path: str, output_wav: str, sample_rate: int = 16000) -> str:
    """
    Extract audio from video using FFmpeg.

    Why 16kHz mono?  Whisper's mel-spectrogram is built for 16kHz.
    Resampling here avoids Whisper doing it internally with a slower path.

    Returns output_wav path.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                          # drop video stream
        "-acodec", "pcm_s16le",         # 16-bit PCM
        "-ar", str(sample_rate),        # sample rate
        "-ac", "1",                     # mono
        output_wav
    ]
    logger.debug(f"FFmpeg extract: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr}")
    logger.info(f"Audio extracted → {output_wav}")
    return output_wav


def mix_dubbed_audio(
    segments: List["Segment"],
    output_path: str,
    total_duration: float,
    original_wav: str,
    config: dict
) -> str:
    """
    Assembles all synced segment WAVs into one full-length dubbed audio track.

    Strategy:
    1. Create a silent numpy array spanning the full video duration.
    2. Place each time-stretched segment audio at its original timestamp.
    3. Optionally blend in the original audio at low volume (for ambience/music).
    4. Normalize and write to WAV.

    Why not just concatenate? Because TTS segments may be shorter than their
    windows, and we want the silence gaps to match the original pacing.
    """
    sample_rate = config.get("sample_rate", 44100)
    orig_vol = config.get("original_audio_volume", 0.08)
    dub_vol = config.get("dubbed_audio_volume", 1.0)
    normalize = config.get("normalize", True)

    total_samples = int(total_duration * sample_rate)
    dubbed_track = np.zeros(total_samples, dtype=np.float32)

    missing_synced = 0
    for seg in segments:
        wav_path = seg.synced_tts_path or seg.raw_tts_path
        if not wav_path or not Path(wav_path).exists():
            missing_synced += 1
            continue

        audio, sr = sf.read(wav_path, dtype="float32")
        if sr != sample_rate:
            # Simple resample — for production use librosa.resample
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)

        # Convert stereo → mono if needed
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        start_sample = int(seg.start * sample_rate)
        end_sample = start_sample + len(audio)

        # Clip if audio overruns the timeline (shouldn't happen after syncing)
        if end_sample > total_samples:
            audio = audio[:total_samples - start_sample]
            end_sample = total_samples

        dubbed_track[start_sample:end_sample] += audio * dub_vol

    if missing_synced > 0:
        logger.warning(f"{missing_synced} segments had no TTS audio — gaps in dubbed track")

    # ── Blend in original audio at low volume ────────────────────────────────
    if orig_vol > 0 and Path(original_wav).exists():
        orig_audio, orig_sr = sf.read(original_wav, dtype="float32")
        if orig_sr != sample_rate:
            import librosa
            orig_audio = librosa.resample(orig_audio, orig_sr=orig_sr, target_sr=sample_rate)
        if orig_audio.ndim > 1:
            orig_audio = orig_audio.mean(axis=1)
        # Trim or pad to match dubbed track length
        if len(orig_audio) > total_samples:
            orig_audio = orig_audio[:total_samples]
        elif len(orig_audio) < total_samples:
            orig_audio = np.pad(orig_audio, (0, total_samples - len(orig_audio)))
        dubbed_track += orig_audio * orig_vol

    # ── Normalize to prevent clipping ────────────────────────────────────────
    if normalize:
        peak = np.max(np.abs(dubbed_track))
        if peak > 0:
            dubbed_track = dubbed_track / peak * 0.95

    # ── Write final WAV ───────────────────────────────────────────────────────
    sf.write(output_path, dubbed_track, sample_rate)
    logger.info(f"Dubbed audio track written → {output_path}")
    return output_path


def get_audio_duration(wav_path: str) -> float:
    """Return duration in seconds of a WAV file."""
    info = sf.info(wav_path)
    return info.duration


def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -40) -> np.ndarray:
    """
    Trim leading and trailing silence from an audio array.
    Used before time-stretching to make the most of the available window.
    """
    try:
        import librosa
        trimmed, _ = librosa.effects.trim(audio, top_db=abs(threshold_db))
        return trimmed
    except Exception:
        return audio  # fallback: return as-is
