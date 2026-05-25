# AI Video Dubber

A local, GPU-accelerated pipeline that transcribes speech from any video, translates it, synthesizes natural-sounding audio in the target language, and renders a new video with the dubbed audio synchronized to the original timing.

Built initially for Bilibili (Chinese) content but works with any video in any language — lectures, interviews, documentaries, podcasts, films.

Also ships a standalone text-to-speech utility (`tts_from_text.py`) that converts `.txt` files to audio in any supported language.

---

## How It Works

```
Video
  └── Extract Audio (FFmpeg)
        └── Transcribe (Whisper / faster-whisper)
              └── Translate (NLLB-200 / SeamlessM4T / MarianMT / LLM)
                    └── Synthesize TTS (Edge-TTS / XTTS / Kokoro)
                          └── Time-Stretch to Fit Original Timing
                                └── Mix Audio
                                      └── Render Final Video (FFmpeg)
```

Each stage is cached independently. Interrupted jobs resume from the last completed stage.

---

## Requirements

- Python 3.10 or higher
- FFmpeg in system PATH
- NVIDIA GPU with CUDA recommended (CPU supported but significantly slower)
- 10–15 GB free disk space for model weights on first run

---

## Installation

```bash
git clone https://github.com/ARt3Mis19/AI-Video-Dubber.git
cd AI-Video-Dubber

python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

FFmpeg installation:
- Windows: https://ffmpeg.org/download.html (add to PATH)
- Linux: `sudo apt install ffmpeg`
- Mac: `brew install ffmpeg`

---

## Usage

### Video Dubbing

Place input videos in the `input/` folder, then run:

```bash
python main.py --input ./input --output ./output
```

Output per video:
```
output/
  video_dubbed.mp4
  video_en.srt
  video_bilingual.srt   (if enabled in config)
```

### Text to Speech

```bash
# Speak the text as-is (English text -> English audio)
python tts_from_text.py --input ./input/script.txt --output ./output

# Telugu voice
python tts_from_text.py --input ./input/script.txt --output ./output --voice te-IN-ShrutiNeural

# Local consistent voice via Kokoro
python tts_from_text.py --input ./input/script.txt --output ./output --engine kokoro

# Auto-translate English text to Telugu then speak
python tts_from_text.py --input ./input/script.txt --output ./output \
  --voice te-IN-ShrutiNeural --translate --target-lang tel_Telu
```

Note: the TTS tool speaks whatever language is written in the file. To output a different language, either write the text in that language directly, or use the `--translate` flag.

### Web UI

```bash
python -m modules.ui
```

Opens at `http://localhost:7860`. All pipeline settings are configurable from the browser.

---

## Configuration

All settings are in `config.yaml`. Key options:

```yaml
transcription:
  model: distil-large-v3        # see model recommendations below
  language: zh                  # source language code, remove for auto-detect
  compute_type: float16         # float16 for GPU, int8 for CPU

translation:
  model: nllb                   # nllb | seamless | marian | llm
  source_lang: zho_Hans         # NLLB language code for input
  target_lang: eng_Latn         # NLLB language code for output

tts:
  engine: edge-tts              # edge-tts | xtts | kokoro | fish-speech | gtts
  voice: en-US-JennyNeural      # voice name for the selected engine
  xtts_speaker_wav: null        # path to reference audio for voice cloning (XTTS)

audio:
  original_audio_volume: 0      # 0 = fully muted, 0.08 = faint background
  dubbed_audio_volume: 1.0

sync:
  stretch_method: rubberband    # rubberband | librosa | sox
  max_stretch_ratio: 1.5        # max slowdown factor
  min_stretch_ratio: 0.75       # max speedup factor

output:
  subtitles: true
  bilingual_subtitles: false
  video_crf: 18                 # 0=lossless, 18=high quality, 23=default
```

---

## Model Recommendations

### Transcription (Whisper)

| Model | VRAM | Speed | Accuracy | Recommended For |
|---|---|---|---|---|
| `tiny` | ~1 GB | Very fast | Low | Testing pipeline only |
| `base` | ~1 GB | Fast | Moderate | Quick drafts |
| `small` | ~2 GB | Fast | Good | Low-resource machines |
| `medium` | ~5 GB | Moderate | Very good | Balanced choice for most users |
| `large-v3` | ~10 GB | Slow | Best | High-end GPU, quality priority |
| `distil-large-v3` | ~6 GB | Fast | Near large-v3 | Best overall — recommended default |

For most users on a mid-range GPU (8–12 GB VRAM): use `distil-large-v3`.
For CPU-only machines: use `small` with `compute_type: int8`.

### Translation

| Model | Quality | Speed | VRAM | Recommended For |
|---|---|---|---|---|
| `marian` | Moderate | Very fast | ~1 GB | Testing, fast turnaround |
| `nllb` | Good | Fast | ~4 GB | General use, best default choice |
| `seamless` | Excellent | Moderate | ~8 GB | Quality-critical work |
| `llm` | Best | Slow | Depends | Natural phrasing, needs Ollama |

For most users: `nllb` (1.3B distilled) is the best balance of speed and quality.
For maximum quality with no VRAM constraint: `seamless` or `llm` with Qwen 2.5 7B via Ollama.

### TTS Engine

| Engine | Quality | Voice Cloning | Internet | Recommended For |
|---|---|---|---|---|
| `gtts` | Low | No | Yes | Last resort fallback |
| `edge-tts` | Good | No | Yes | Getting started, 300+ voices |
| `kokoro` | Good | No | No | Consistent local voice, minimal VRAM |
| `xtts` | Excellent | Yes | No | Best local quality, voice cloning |
| `fish-speech` | Excellent | Yes | No | Alternative cloning option |

For most users starting out: `edge-tts` (no setup, free, many languages).
For consistent offline quality: `kokoro`.
For voice cloning (dub in your own voice): `xtts` with a 6–30 second reference clip.

---

## Language Support

### Source Languages
Whisper supports 99 languages. Set `language` in config or omit for automatic detection.

Common codes: `en`, `zh`, `ja`, `ko`, `hi`, `es`, `fr`, `de`, `ar`, `pt`, `ru`

### Target Languages

| Language | NLLB Code | Edge-TTS Voice (Female) | Edge-TTS Voice (Male) |
|---|---|---|---|
| English | `eng_Latn` | `en-US-JennyNeural` | `en-US-EricNeural` |
| Telugu | `tel_Telu` | `te-IN-ShrutiNeural` | `te-IN-MohanNeural` |
| Hindi | `hin_Deva` | `hi-IN-SwaraNeural` | `hi-IN-MadhurNeural` |
| Tamil | `tam_Taml` | `ta-IN-PallaviNeural` | `ta-IN-ValluvarNeural` |
| Kannada | `kan_Knda` | `kn-IN-SapnaNeural` | `kn-IN-GaganNeural` |
| Malayalam | `mal_Mlym` | `ml-IN-SobhanaNeural` | `ml-IN-MidhunNeural` |
| Bengali | `ben_Beng` | `bn-IN-TanishaaNeural` | `bn-IN-BashkarNeural` |
| Spanish | `spa_Latn` | `es-ES-ElviraNeural` | `es-ES-AlvaroNeural` |
| French | `fra_Latn` | `fr-FR-DeniseNeural` | `fr-FR-HenriNeural` |
| German | `deu_Latn` | `de-DE-KatjaNeural` | `de-DE-ConradNeural` |
| Japanese | `jpn_Jpan` | `ja-JP-NanamiNeural` | `ja-JP-KeitaNeural` |
| Arabic | `arb_Arab` | `ar-SA-ZariyahNeural` | `ar-SA-HamedNeural` |
| Portuguese | `por_Latn` | `pt-BR-FranciscaNeural` | `pt-BR-AntonioNeural` |
| Russian | `rus_Cyrl` | `ru-RU-SvetlanaNeural` | `ru-RU-DmitryNeural` |

Full NLLB language list: https://github.com/facebookresearch/flores/blob/main/flores200/README.md

---

## Project Structure

```
AI-Video-Dubber/
├── main.py                 # CLI entry point for video dubbing
├── tts_from_text.py        # Standalone text-to-speech utility
├── config.yaml             # Central configuration file
├── requirements.txt
├── modules/
│   ├── pipeline.py         # Orchestrates all stages
│   ├── transcription.py    # Whisper speech recognition
│   ├── translation.py      # NLLB / Seamless / Marian / LLM translation
│   ├── tts.py              # TTS synthesis backends
│   ├── sync.py             # Time-stretching for audio sync
│   ├── audio_utils.py      # Audio extraction and mixing
│   ├── video_render.py     # Final video rendering via FFmpeg
│   ├── config.py           # Config loading and defaults
│   ├── logger.py           # Logging
│   └── ui.py               # Gradio web interface
├── input/                  # Place videos or text files here
├── output/                 # Processed files written here
├── cache/                  # Per-video intermediate files
└── logs/                   # Timestamped run logs
```

---

## Caching and Resume

Each stage writes its output to `cache/<video_name>/`. Re-running a job skips already-completed stages automatically.

To reprocess from scratch:
```bash
# Windows
rd /s /q cache\video_name

# Linux / Mac
rm -rf cache/video_name
```

---

## Known Issues and Fixes

**`NllbTokenizer has no attribute lang_code_to_id`**

Occurs with `transformers >= 4.38`. Fix in `modules/translation.py` line 171:

```python
# Replace this
forced_bos = self._tokenizer.lang_code_to_id[tgt_lang]

# With this
forced_bos = self._tokenizer.convert_tokens_to_ids(tgt_lang)
```

**Original audio still audible after setting volume to 0**

The old mixed audio is cached. Delete the cache and re-run:
```bash
rd /s /q cache
```

**Inconsistent voice or distortion across segments**

Caused by aggressive time-stretching. Tighten the ratio bounds and switch to a local engine:
```yaml
tts:
  engine: kokoro
sync:
  max_stretch_ratio: 1.5
  min_stretch_ratio: 0.75
  stretch_method: rubberband
```

**Out of VRAM**
```yaml
transcription:
  model: medium
  compute_type: int8
```

**HuggingFace symlink warning on Windows**

Cosmetic only. Enable Windows Developer Mode or run as Administrator to suppress it.

---

## Contributing

Pull requests are welcome. Areas that would benefit from contribution:
- Speaker diarization with per-speaker voice assignment
- Lip-sync alignment post-processing
- Direct URL input (YouTube, Bilibili)
- Streaming / real-time mode

---

## License

MIT
