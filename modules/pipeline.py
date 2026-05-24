"""
modules/pipeline.py — Main orchestration engine
================================================
The Pipeline class drives one video through all stages,
with resume support, JSON metadata logging, and rich
progress reporting. run_batch() loops over a list of
video files and calls run_single() for each.

Stage order:
  1. extract_audio      → .wav
  2. transcribe         → list of Segment objects
  3. translate          → same Segment list, .en_text filled
  4. synthesize_tts     → per-segment .wav files
  5. sync_audio         → time-stretched per-segment .wav
  6. mix_audio          → combined dubbed track .wav
  7. render_video       → final .mp4 with dubbed audio + subtitles
"""

import json
import time
import shutil
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.table import Table

from modules.logger import setup_logger
from modules.transcription import Transcriber
from modules.translation import Translator
from modules.tts import TTSEngine
from modules.sync import AudioSyncer
from modules.video_render import VideoRenderer
from modules.audio_utils import extract_audio, mix_dubbed_audio

logger = setup_logger("pipeline")
console = Console()


@dataclass
class Segment:
    """One speech segment with timestamps, text, and file paths."""
    index: int
    start: float        # seconds
    end: float          # seconds
    zh_text: str        # original Chinese ASR text
    en_text: str = ""   # translated English text
    raw_tts_path: str = ""   # TTS audio before time-stretching
    synced_tts_path: str = ""  # after time-stretching to fit timestamp window
    words: List[dict] = field(default_factory=list)  # word-level timestamps

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class JobMeta:
    """Tracks the full state of a single video job for resume support."""
    video_name: str
    status: str = "pending"     # pending | transcribed | translated | tts | synced | done | failed
    error: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    segments_count: int = 0
    paths: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, config: dict):
        self.config = config
        self.device = self._resolve_device()
        logger.info(f"Pipeline initialized | device={self.device}")

        # Lazy-init heavy models on first use
        self._transcriber: Optional[Transcriber] = None
        self._translator: Optional[Translator] = None
        self._tts: Optional[TTSEngine] = None
        self._syncer: Optional[AudioSyncer] = None
        self._renderer: Optional[VideoRenderer] = None

    # ─── Public API ──────────────────────────────────────────────────────────

    def run_batch(self, videos: List[Path], output_dir: Path):
        """Process every video in the list, with progress tracking."""
        console.print(Panel(
            f"[bold cyan]🎬 BiliBili AI Dubber[/]\n"
            f"Videos: [yellow]{len(videos)}[/]  |  "
            f"Output: [green]{output_dir}[/]  |  "
            f"Device: [magenta]{self.device}[/]",
            expand=False
        ))

        results = []
        for i, video_path in enumerate(videos):
            console.rule(f"[bold]{i+1}/{len(videos)}: {video_path.name}")
            meta = self.run_single(video_path, output_dir)
            results.append(meta)
            self._print_summary(meta)

        self._print_batch_summary(results)

    def run_single(self, video_path: Path, output_dir: Path) -> JobMeta:
        """
        Full pipeline for one video. Returns JobMeta with final status.
        Creates a subdirectory per video for all intermediate files.
        """
        job_dir = output_dir / video_path.stem
        job_dir.mkdir(parents=True, exist_ok=True)
        meta_path = job_dir / "job_meta.json"

        # ── Resume logic ─────────────────────────────────────────────────────
        meta = self._load_or_create_meta(video_path.name, meta_path)
        if meta.status == "done" and self.config["system"].get("resume"):
            console.print(f"[green]✓ Already completed, skipping:[/] {video_path.name}")
            return meta

        meta.start_time = time.time()
        meta.status = "pending"

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TimeElapsedColumn(),
                console=console
            ) as progress:

                # ── Stage 1: Extract audio ────────────────────────────────
                if meta.status in ("pending",):
                    task = progress.add_task("[cyan]Extracting audio...", total=None)
                    wav_path = job_dir / "audio_original.wav"
                    if not wav_path.exists():
                        extract_audio(str(video_path), str(wav_path))
                    meta.paths["wav"] = str(wav_path)
                    progress.update(task, completed=True, description="[green]✓ Audio extracted")

                # ── Stage 2: Transcribe ───────────────────────────────────
                segments_path = job_dir / "segments.json"
                if meta.status in ("pending",) or not segments_path.exists():
                    task = progress.add_task("[cyan]Transcribing (Whisper)...", total=None)
                    transcriber = self._get_transcriber()
                    segments = transcriber.transcribe(str(wav_path))
                    self._save_segments(segments, segments_path)
                    meta.segments_count = len(segments)
                    meta.status = "transcribed"
                    self._save_meta(meta, meta_path)
                    progress.update(task, completed=True,
                                    description=f"[green]✓ Transcribed {len(segments)} segments")
                else:
                    segments = self._load_segments(segments_path)
                    logger.info(f"Loaded {len(segments)} segments from cache")

                # ── Stage 3: Translate ────────────────────────────────────
                if meta.status in ("transcribed",) or not all(s.en_text for s in segments):
                    task = progress.add_task("[cyan]Translating (zh→en)...", total=len(segments))
                    translator = self._get_translator()
                    segments = translator.translate_segments(segments,
                                                             progress=progress, task_id=task)
                    self._save_segments(segments, segments_path)
                    meta.status = "translated"
                    self._save_meta(meta, meta_path)
                    progress.update(task, completed=len(segments),
                                    description=f"[green]✓ Translated {len(segments)} segments")

                # ── Stage 4: Write SRT subtitles ──────────────────────────
                task = progress.add_task("[cyan]Writing subtitles...", total=None)
                srt_en = job_dir / f"{video_path.stem}_en.srt"
                srt_bilingual = job_dir / f"{video_path.stem}_bilingual.srt"
                self._write_srt(segments, srt_en, mode="english")
                if self.config["output"].get("bilingual_subtitles"):
                    self._write_srt(segments, srt_bilingual, mode="bilingual")
                meta.paths["srt_en"] = str(srt_en)
                progress.update(task, completed=True, description="[green]✓ Subtitles written")

                # ── Stage 5: TTS synthesis ────────────────────────────────
                tts_dir = job_dir / "tts_raw"
                tts_dir.mkdir(exist_ok=True)
                if meta.status in ("translated",):
                    task = progress.add_task("[cyan]Generating TTS audio...",
                                             total=len(segments))
                    tts_engine = self._get_tts()
                    segments = tts_engine.synthesize_segments(
                        segments, tts_dir,
                        progress=progress, task_id=task
                    )
                    self._save_segments(segments, segments_path)
                    meta.status = "tts"
                    self._save_meta(meta, meta_path)
                    progress.update(task, completed=len(segments),
                                    description="[green]✓ TTS audio generated")

                # ── Stage 6: Time-sync / stretch ─────────────────────────
                sync_dir = job_dir / "tts_synced"
                sync_dir.mkdir(exist_ok=True)
                if meta.status in ("tts",):
                    task = progress.add_task("[cyan]Syncing audio timing...",
                                             total=len(segments))
                    syncer = self._get_syncer()
                    segments = syncer.sync_segments(segments, sync_dir,
                                                    progress=progress, task_id=task)
                    self._save_segments(segments, segments_path)
                    meta.status = "synced"
                    self._save_meta(meta, meta_path)
                    progress.update(task, completed=len(segments),
                                    description="[green]✓ Audio synced")

                # ── Stage 7: Mix dubbed audio ─────────────────────────────
                task = progress.add_task("[cyan]Mixing audio tracks...", total=None)
                dubbed_wav = job_dir / "dubbed_audio.wav"
                original_dur = self._get_video_duration(str(video_path))
                mix_dubbed_audio(
                    segments=segments,
                    output_path=str(dubbed_wav),
                    total_duration=original_dur,
                    original_wav=str(wav_path),
                    config=self.config["audio"]
                )
                meta.paths["dubbed_wav"] = str(dubbed_wav)
                progress.update(task, completed=True, description="[green]✓ Audio mixed")

                # ── Stage 8: Render final video ───────────────────────────
                task = progress.add_task("[cyan]Rendering final video...", total=None)
                final_video = output_dir / f"{video_path.stem}_dubbed.mp4"
                renderer = self._get_renderer()
                renderer.render(
                    input_video=str(video_path),
                    dubbed_audio=str(dubbed_wav),
                    subtitle_file=str(srt_en) if self.config["output"]["subtitles"] else None,
                    output_path=str(final_video)
                )
                meta.paths["final_video"] = str(final_video)
                # Copy subtitle to output root for convenience
                shutil.copy2(str(srt_en), output_dir / srt_en.name)
                progress.update(task, completed=True, description="[green]✓ Video rendered")

            meta.status = "done"
            meta.end_time = time.time()
            self._save_meta(meta, meta_path)

        except Exception as e:
            meta.status = "failed"
            meta.error = str(e)
            meta.end_time = time.time()
            self._save_meta(meta, meta_path)
            logger.exception(f"Pipeline failed for {video_path.name}: {e}")
            console.print(f"[bold red]✗ Failed:[/] {e}")

        return meta

    # ─── Lazy model accessors ─────────────────────────────────────────────

    def _get_transcriber(self) -> "Transcriber":
        if self._transcriber is None:
            self._transcriber = Transcriber(self.config["transcription"], self.device)
        return self._transcriber

    def _get_translator(self) -> "Translator":
        if self._translator is None:
            self._translator = Translator(self.config["translation"], self.device)
        return self._translator

    def _get_tts(self) -> "TTSEngine":
        if self._tts is None:
            self._tts = TTSEngine(self.config["tts"], self.device)
        return self._tts

    def _get_syncer(self) -> "AudioSyncer":
        if self._syncer is None:
            self._syncer = AudioSyncer(self.config["sync"])
        return self._syncer

    def _get_renderer(self) -> "VideoRenderer":
        if self._renderer is None:
            self._renderer = VideoRenderer(self.config["output"])
        return self._renderer

    # ─── Utilities ───────────────────────────────────────────────────────────

    def _resolve_device(self) -> str:
        device = self.config["system"].get("device", "auto")
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds using FFprobe."""
        import subprocess, json
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])

    def _write_srt(self, segments: List[Segment], path: Path, mode: str = "english"):
        """
        Write SRT subtitle file.
        mode='english'   → only English
        mode='bilingual' → Chinese line above English line
        """
        def ts(secs: float) -> str:
            h = int(secs // 3600)
            m = int((secs % 3600) // 60)
            s = int(secs % 60)
            ms = int((secs - int(secs)) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        with open(path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                text = seg.en_text if mode == "english" else f"{seg.zh_text}\n{seg.en_text}"
                f.write(f"{i}\n{ts(seg.start)} --> {ts(seg.end)}\n{text}\n\n")

    def _save_segments(self, segments: List[Segment], path: Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(s) for s in segments], f, ensure_ascii=False, indent=2)

    def _load_segments(self, path: Path) -> List[Segment]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [Segment(**d) for d in data]

    def _load_or_create_meta(self, video_name: str, path: Path) -> JobMeta:
        if path.exists():
            with open(path) as f:
                d = json.load(f)
            return JobMeta(**d)
        return JobMeta(video_name=video_name)

    def _save_meta(self, meta: JobMeta, path: Path):
        with open(path, "w") as f:
            json.dump(asdict(meta), f, indent=2)

    def _print_summary(self, meta: JobMeta):
        elapsed = meta.end_time - meta.start_time
        status_color = "green" if meta.status == "done" else "red"
        console.print(
            f"[{status_color}]{meta.status.upper()}[/] | "
            f"{meta.video_name} | "
            f"{meta.segments_count} segments | "
            f"{elapsed:.1f}s"
        )

    def _print_batch_summary(self, results: List[JobMeta]):
        done = sum(1 for r in results if r.status == "done")
        failed = sum(1 for r in results if r.status == "failed")
        table = Table(title="Batch Summary", show_header=True)
        table.add_column("Video", style="cyan")
        table.add_column("Status")
        table.add_column("Segments", justify="right")
        table.add_column("Time", justify="right")
        for r in results:
            color = "green" if r.status == "done" else "red"
            table.add_row(
                r.video_name,
                f"[{color}]{r.status}[/]",
                str(r.segments_count),
                f"{r.end_time - r.start_time:.1f}s"
            )
        console.print(table)
        console.print(f"\n[bold]Done: {done}  Failed: {failed}  Total: {len(results)}[/]")
