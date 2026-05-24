"""
modules/video_render.py — Final video assembly with FFmpeg
==========================================================
Takes the original video, dubbed audio WAV, and optional
subtitle SRT file → writes final dubbed MP4.

Why re-encode at all instead of stream-copy?
  If we burn subtitles or change audio tracks, we must re-encode.
  CRF 18 with libx264 gives near-lossless quality.
  For hardware acceleration on RTX 6000 Ada, use h264_nvenc.

Output options:
  - Soft subtitles: embedded in video, user can toggle (recommended)
  - Hard subtitles (burned in): always visible, slightly lower quality
  - Stream copy: only if no subtitles, fastest option
"""

import subprocess
import shutil
from pathlib import Path
from modules.logger import setup_logger

logger = setup_logger("video_render")


class VideoRenderer:
    def __init__(self, config: dict):
        self.config = config
        self._check_ffmpeg()

    def _check_ffmpeg(self):
        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "FFmpeg not found in PATH. "
                "Install from https://ffmpeg.org/download.html"
            )

    def render(
        self,
        input_video: str,
        dubbed_audio: str,
        subtitle_file: str | None,
        output_path: str
    ):
        """
        Assemble final video:
          - Original video track (re-encoded for subtitle support)
          - Dubbed audio WAV as new audio track
          - Optional soft subtitle track from SRT file
        """
        video_codec = self.config.get("video_codec", "libx264")
        crf = self.config.get("video_crf", 18)
        audio_codec = self.config.get("audio_codec", "aac")
        audio_bitrate = self.config.get("audio_bitrate", "192k")

        # Try NVENC first for hardware acceleration, fall back to libx264
        if video_codec == "libx264":
            video_codec = self._get_best_video_codec()

        cmd = [
            "ffmpeg", "-y",
            "-i", input_video,       # input 0: original video
            "-i", dubbed_audio,      # input 1: dubbed audio
        ]

        if subtitle_file:
            cmd += ["-i", subtitle_file]  # input 2: subtitles

        # Map: video from input 0, audio from input 1
        cmd += [
            "-map", "0:v:0",    # video track from original
            "-map", "1:a:0",    # audio from dubbed WAV
        ]

        if subtitle_file:
            cmd += ["-map", "2:s:0"]  # subtitle track

        # Video encoding
        if "nvenc" in video_codec:
            cmd += [
                "-c:v", video_codec,
                "-preset", "p5",           # NVENC preset (p1=fast, p7=quality)
                "-cq", str(crf),           # constant quality for NVENC
                "-rc", "vbr",
                "-b:v", "0",
            ]
        else:
            cmd += [
                "-c:v", video_codec,
                "-crf", str(crf),
                "-preset", "slow",         # libx264 preset
                "-pix_fmt", "yuv420p",     # wide compatibility
            ]

        # Audio encoding
        cmd += [
            "-c:a", audio_codec,
            "-b:a", audio_bitrate,
        ]

        # Subtitle codec
        if subtitle_file:
            cmd += [
                "-c:s", "mov_text",        # MP4-compatible subtitle codec
                "-metadata:s:s:0", "language=eng",
            ]

        # Copy original metadata
        cmd += [
            "-movflags", "+faststart",     # web-optimized: moov atom at start
            output_path
        ]

        logger.info(f"Rendering video: {Path(output_path).name}")
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")

        result = subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="ignore")
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg render failed:\n{result.stderr[-500:]}"
            )
        logger.info(f"Video rendered → {output_path}")

    def _get_best_video_codec(self) -> str:
        """
        Detect whether NVENC is available on this system.
        RTX 6000 Ada supports h264_nvenc with excellent quality.
        """
        try:
            result = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-encoders"],
                capture_output=True, text=True
            )
            if "h264_nvenc" in result.stdout:
                logger.info("Using h264_nvenc (NVIDIA hardware acceleration)")
                return "h264_nvenc"
        except Exception:
            pass
        logger.info("Using libx264 (software encoding)")
        return "libx264"

    def render_with_burned_subtitles(
        self,
        input_video: str,
        dubbed_audio: str,
        subtitle_file: str,
        output_path: str
    ):
        """
        Alternative render: burn subtitles directly into video pixels.
        Slower but subtitles are always visible regardless of player.
        """
        video_codec = self._get_best_video_codec()
        crf = self.config.get("video_crf", 18)

        font = self.config.get("subtitle_font", "Arial")
        font_size = self.config.get("subtitle_font_size", 22)

        # Escape path for FFmpeg filter syntax
        sub_path_escaped = subtitle_file.replace("\\", "/").replace(":", "\\:")

        vf = (
            f"subtitles='{sub_path_escaped}'"
            f":force_style='FontName={font},FontSize={font_size},"
            f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            f"Outline=2,Shadow=1'"
        )

        cmd = [
            "ffmpeg", "-y",
            "-i", input_video,
            "-i", dubbed_audio,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-vf", vf,
            "-c:v", video_codec,
            "-crf" if "nvenc" not in video_codec else "-cq", str(crf),
            "-c:a", "aac",
            "-b:a", self.config.get("audio_bitrate", "192k"),
            "-movflags", "+faststart",
            output_path
        ]

        result = subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="ignore")
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg burned subtitle render failed:\n{result.stderr[-500:]}")
        logger.info(f"Video with burned subtitles → {output_path}")
