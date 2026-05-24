# 🎬 BiliBili AI Dubber

**Chinese Speech → Natural English Audio | Local GPU Pipeline**

Full AI dubbing pipeline for Bilibili videos. Transcribes Chinese speech with Whisper, translates to fluent English with NLLB-200 or an LLM, generates natural voice with XTTS-v2 or Edge-TTS, syncs timing with rubberband time-stretching, and outputs a complete dubbed MP4 with subtitles — all locally, no subscriptions.

---

## 📋 Table of Contents

1. [Features](#features)
2. [Quick Start](#quick-start)
3. [Full Installation (Windows)](#full-installation-windows)
4. [Folder Structure](#folder-structure)
5. [Usage — CLI](#usage--cli)
6. [Usage — Web UI](#usage--web-ui)
7. [Pipeline Explained](#pipeline-explained)
8. [Model Recommendations](#model-recommendations)
9. [config.yaml Reference](#configyaml-reference)
10. [Output Files](#output-files)
11. [Advanced Features](#advanced-features)
12. [Troubleshooting](#troubleshooting)

---

## ✨ Features

- 🔊 **Full audio dubbing** — not just subtitles. Actual English voice audio
- 🎯 **Timing-synced** — TTS audio time-stretched to match original timestamps
- 🧠 **Multiple translation backends** — NLLB-200, SeamlessM4T, MarianMT, or LLM (Qwen)
- 🎙 **Multiple TTS engines** — XTTS-v2, Edge-TTS, Kokoro, Fish Speech
- 🗣 **Voice cloning** — XTTS-v2 can clone any speaker from 6 seconds of audio
- 📺 **Batch processing** — automatically processes every video in a folder
- ♻️ **Resume support** — interrupted jobs continue from where they left off
- 📊 **Rich progress display** — per-stage progress bars and batch summary
- 🌍 **Bilingual subtitles** — optional Chinese + English SRT
- ⚡ **CUDA acceleration** — all models run on NVIDIA GPU
- 🖥 **Gradio web UI** — no command line required
- 💾 **JSON metadata** — full job logs for debugging

---

## 🚀 Quick Start

```bash
# 1. Install (see Full Installation below for first-time setup)
call install_windows.bat

# 2. Activate virtual environment
call venv\Scripts\activate.bat

# 3. Put your Bilibili .mp4 / .mkv files in ./input/

# 4. Run with defaults (Edge-TTS + NLLB translation)
python main.py --input ./input --output ./output

# 5. Or launch the web UI
python main.py --ui
```

---

## 🛠 Full Installation (Windows)

### Prerequisites

**Python 3.10 or 3.11** (NOT 3.12 — some TTS packages don't support it yet)
- Download from https://www.python.org/downloads/
- ⚠ Check **"Add Python to PATH"** during installation

**FFmpeg**
1. Download from https://www.gyan.dev/ffmpeg/builds/ → `ffmpeg-release-essentials.zip`
2. Extract to `C:\ffmpeg\`
3. Add `C:\ffmpeg\bin` to your system PATH:
   - Windows search → "Edit the system environment variables"
   - Environment Variables → System Variables → Path → New → `C:\ffmpeg\bin`
4. Open a new terminal and test: `ffmpeg -version`

**NVIDIA GPU Drivers**
- Make sure you have the latest drivers: https://www.nvidia.com/drivers
- Verify CUDA is available: `nvidia-smi`

---

### Step-by-step installation

```bat
REM Run the automated installer:
install_windows.bat

REM Or manually:

REM 1. Create and activate virtual environment
python -m venv venv
call venv\Scripts\activate.bat

REM 2. Upgrade pip
python -m pip install --upgrade pip setuptools wheel

REM 3. Install PyTorch with CUDA 12.4 (RTX 6000 Ada uses CUDA 12.x)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM 4. Verify GPU detected
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"

REM 5. Install all other dependencies
pip install -r requirements.txt

REM 6. Install faster-whisper (transcription)
pip install faster-whisper

REM 7. OPTIONAL: Install XTTS-v2 for local voice cloning (~2GB download)
pip install TTS

REM 8. OPTIONAL: Install Kokoro TTS (fast local, great quality)
pip install kokoro misaki[en]

REM 9. OPTIONAL: Install pyrubberband for high-quality time-stretching
pip install pyrubberband
REM   pyrubberband also needs the rubberband command-line tool:
REM   Download rubberband-cli for Windows from https://breakfastquay.com/rubberband/
REM   and add to PATH.

REM 10. Verify everything
python test_install.py
```

---

### Install Ollama for LLM Translation (optional, best quality)

Ollama lets you run Qwen 2.5 locally for highest-quality translations.

```bat
REM 1. Download and install Ollama from https://ollama.ai
REM 2. Pull Qwen 2.5 7B (recommended for translation quality):
ollama pull qwen2.5:7b

REM 3. Test it's working:
ollama run qwen2.5:7b "Translate to English: 你好世界"

REM 4. Update config.yaml:
REM    translation:
REM      model: llm
REM      llm_model: qwen2.5:7b
```

---

## 📁 Folder Structure

```
bilibili_dubber/
│
├── main.py                  ← Entry point (CLI + UI launcher)
├── config.yaml              ← All settings (edit this)
├── requirements.txt         ← Python dependencies
├── install_windows.bat      ← Automated Windows installer
├── test_install.py          ← Verify installation
├── README.md
│
├── modules/
│   ├── __init__.py
│   ├── pipeline.py          ← Main orchestrator
│   ├── config.py            ← Config loading with defaults
│   ├── logger.py            ← Centralized logging
│   ├── transcription.py     ← Whisper ASR
│   ├── translation.py       ← NLLB / SeamlessM4T / MarianMT / LLM
│   ├── tts.py               ← XTTS-v2 / Edge-TTS / Kokoro / Fish Speech
│   ├── sync.py              ← Time-stretch TTS to fit timestamps
│   ├── audio_utils.py       ← FFmpeg audio extraction, mixing
│   ├── video_render.py      ← Final video assembly (FFmpeg)
│   └── ui.py                ← Gradio web UI
│
├── input/                   ← PUT YOUR VIDEOS HERE
│   ├── video1.mp4
│   └── video2.mkv
│
├── output/                  ← RESULTS GO HERE
│   ├── video1_dubbed.mp4    ← Final dubbed video
│   ├── video1_en.srt        ← English subtitles
│   └── video1/              ← Intermediate files (for resume)
│       ├── audio_original.wav
│       ├── segments.json    ← All transcription + translation data
│       ├── dubbed_audio.wav
│       ├── job_meta.json    ← Job status for resume
│       ├── tts_raw/         ← Per-segment TTS before time-stretch
│       └── tts_synced/      ← After time-stretch
│
├── models/                  ← Downloaded models cached here
├── cache/                   ← Translation cache
└── logs/                    ← Run logs (timestamped)
```

---

## 💻 Usage — CLI

```bash
# Activate venv first
call venv\Scripts\activate.bat

# Basic usage (uses config.yaml defaults)
python main.py --input ./input --output ./output

# Specify models explicitly
python main.py --input ./input --output ./output \
  --whisper-model large-v3 \
  --translation-model nllb \
  --tts-engine edge-tts \
  --voice en-US-JennyNeural

# Use LLM translation (requires Ollama running)
python main.py --input ./input --output ./output \
  --translation-model llm

# Generate bilingual subtitles
python main.py --input ./input --output ./output --bilingual

# Resume interrupted batch
python main.py --input ./input --output ./output --resume

# Dry run — see what would be processed
python main.py --input ./input --output ./output --dry-run

# Launch Gradio web UI
python main.py --ui
```

### All CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | `./input` | Input video folder |
| `--output` | `./output` | Output folder |
| `--config` | `./config.yaml` | Config file path |
| `--whisper-model` | `large-v3` | Whisper model size |
| `--translation-model` | `nllb` | Translation backend |
| `--tts-engine` | `edge-tts` | TTS engine |
| `--voice` | `en-US-JennyNeural` | Voice name |
| `--bilingual` | off | Generate bilingual SRT |
| `--resume` | off | Skip completed videos |
| `--device` | `auto` | Force cuda or cpu |
| `--dry-run` | off | Preview without running |
| `--ui` | off | Launch Gradio instead |

---

## 🖥 Usage — Web UI

```bash
python main.py --ui
# Open http://localhost:7860 in your browser
```

The UI lets you:
- Browse to your input/output folders
- Choose translation model and TTS engine
- Select voice from a dropdown
- Toggle bilingual subtitles and resume
- Watch live log output
- Stop processing mid-batch

---

## 🔧 Pipeline Explained

### Stage 1: Extract Audio
`FFmpeg` extracts mono 16kHz WAV from the video.
Why 16kHz? Whisper's mel-spectrogram input is designed for this sample rate.

### Stage 2: Transcribe
`faster-whisper large-v3` transcribes Chinese speech with:
- Silero VAD filtering (skips non-speech)
- Word-level timestamps (for sync)
- Forced Chinese language (improves accuracy on mixed content)

### Stage 3: Translate
`NLLB-200 1.3B` or LLM translates each segment.
Batching multiple segments together gives more context = better translation.

### Stage 4: TTS Synthesis
`Edge-TTS` or `XTTS-v2` generates English audio per segment.
Each segment is saved as a separate WAV file.

### Stage 5: Time-Sync
`pyrubberband` stretches or compresses each TTS clip to fit the original timestamp window:
- ratio = window_duration / tts_duration
- Clamped to [0.65, 2.0] for natural-sounding speech
- Silence trimmed first to maximize available space

### Stage 6: Mix Audio
All synced segments are placed on a timeline at their original timestamps.
Original audio is mixed in at 8% volume to preserve background music/ambience.

### Stage 7: Render Video
`FFmpeg` combines original video + dubbed audio + subtitle track into final MP4.
Uses NVENC hardware encoding on RTX 6000 Ada for fast render.

---

## 🧠 Model Recommendations

### For your RTX 6000 Ada (48GB VRAM)

| Stage | Recommended | Notes |
|-------|-------------|-------|
| Transcription | `large-v3` | Best accuracy, fits easily in 48GB |
| Translation | `nllb-200-1.3B` | Fast, good quality |
| Translation (best) | `llm` + `qwen2.5:7b` | Most natural English phrasing |
| TTS | `xtts-v2` | Best local quality + voice cloning |
| TTS (online) | `edge-tts` | Free, no VRAM needed, very natural |
| Time-stretch | `rubberband` | Best speech quality at high ratios |

### Quality presets

**Fast** (test your setup):
```yaml
transcription: { model: medium }
translation: { model: marian }
tts: { engine: edge-tts }
```

**Balanced** (recommended default):
```yaml
transcription: { model: large-v3 }
translation: { model: nllb, nllb_model: facebook/nllb-200-distilled-1.3B }
tts: { engine: edge-tts, voice: en-US-JennyNeural }
```

**Best quality** (YouTube-grade):
```yaml
transcription: { model: large-v3 }
translation: { model: llm, llm_model: qwen2.5:14b }
tts: { engine: xtts, xtts_speaker_wav: ./reference.wav }
sync: { stretch_method: rubberband }
```

---

## ⚙ config.yaml Reference

See `config.yaml` for the fully commented version. Key settings:

```yaml
# Keep original audio faintly for background music
audio:
  original_audio_volume: 0.08   # 0 = fully silent, 0.15 = clearly audible

# Max/min TTS speed adjustment
sync:
  max_stretch_ratio: 2.0   # max slowdown
  min_stretch_ratio: 0.65  # max speedup

# Video quality
output:
  video_crf: 18   # 18 = high quality, 23 = default
```

---

## 📦 Output Files

Per video, you get:

| File | Description |
|------|-------------|
| `{name}_dubbed.mp4` | Final dubbed video with English audio |
| `{name}_en.srt` | English subtitle file |
| `{name}_bilingual.srt` | Chinese + English (if enabled) |
| `{name}/segments.json` | All transcript/translation data |
| `{name}/job_meta.json` | Job status for resume |

---

## 🔬 Advanced Features

### Voice Cloning with XTTS-v2

Record or extract 6–30 seconds of clean speech from the speaker:

```bash
# Extract first 30 seconds from your video as reference audio
ffmpeg -i input.mp4 -ss 0 -t 30 -vn -ar 22050 -ac 1 reference.wav
```

Then set in config.yaml:
```yaml
tts:
  engine: xtts
  xtts_speaker_wav: ./reference.wav
```

XTTS-v2 will clone the speaker's voice characteristics for the English output.

### Speaker Diarization

To use different voices for different speakers, install pyannote:

```bash
# Accept license at https://huggingface.co/pyannote/speaker-diarization-3.1
pip install pyannote.audio
```

Then set in config.yaml:
```yaml
transcription:
  diarization: true
  hf_token: your_huggingface_token_here
```

Each detected speaker will get a separate voice assigned.

### Translation Memory Cache

The pipeline caches translations in `./cache/` so re-processing the same video
(e.g., after changing TTS voice) doesn't re-translate.

### LLM Translation with Ollama

Best quality option. Qwen 2.5 understands Chinese cultural context.

```bash
# Install Ollama from https://ollama.ai
ollama pull qwen2.5:14b   # 14B for higher quality

# Update config.yaml
translation:
  model: llm
  llm_model: qwen2.5:14b
```

---

## 🔧 Troubleshooting

### "CUDA not available"
```
python -c "import torch; print(torch.cuda.is_available())"
```
- Make sure NVIDIA drivers are up to date: https://www.nvidia.com/drivers
- Reinstall PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu124 --force-reinstall`
- Check `nvidia-smi` runs without error

### "FFmpeg not found"
- Confirm FFmpeg is in PATH: open a new terminal and run `ffmpeg -version`
- After adding to PATH, close and reopen your terminal
- Or hardcode the path: edit `modules/video_render.py` and `modules/audio_utils.py`,
  replace `"ffmpeg"` with `r"C:\ffmpeg\bin\ffmpeg.exe"`

### "No module named 'faster_whisper'"
```bat
call venv\Scripts\activate.bat
pip install faster-whisper
```

### Whisper transcription is inaccurate
- Make sure `language: zh` is set in config.yaml
- Try a larger model: `model: large-v3`
- If audio has music/noise, set `noise_reduction: true` (slower)

### Translation quality is poor
- Switch to LLM translation: `model: llm` (needs Ollama)
- Or try SeamlessM4T: `model: seamless`
- Check that the transcription is accurate first — bad ASR → bad translation

### TTS sounds robotic / unnatural
- Edge-TTS is already quite natural for free
- For best quality, install XTTS-v2: `pip install TTS`
- Try different voices in the `--voice` flag
- Slow down TTS: set `tts: { speed: 0.9 }`

### Audio is out of sync
- Check that `word_timestamps: true` in config.yaml
- Increase `segment_gap_ms` to add more breathing room
- Check the `tts_synced/` folder — are the durations close to the windows?
- Install pyrubberband for better time-stretching quality

### "OutOfMemoryError" on GPU
- Reduce Whisper model: `medium` or `small`
- Use MarianMT instead of NLLB: `model: marian`
- Set `compute_type: int8` for Whisper
- The pipeline unloads each model before loading the next, so 48GB should be fine
  for any combination. If you have issues, add `unload: true` in config under each stage.

### Edge-TTS fails with network error
- Edge-TTS requires internet access
- Switch to a local engine: `tts: { engine: kokoro }` or `xtts`
- Check your firewall isn't blocking Python

### Video render is very slow
- On RTX 6000 Ada, NVENC hardware encoding should be auto-detected
- Verify: look for "Using h264_nvenc" in the log
- Force it: `output: { video_codec: h264_nvenc }`

### Resume not working
- Check that `./output/{video_name}/job_meta.json` exists
- Make sure `--resume` flag is passed or `system: { resume: true }` in config.yaml
- To force re-process, delete the video's subfolder: `output\video_name\`

---

## 🙏 Credits & Licenses

| Tool | License | Notes |
|------|---------|-------|
| faster-whisper | MIT | Whisper model weights: MIT (OpenAI) |
| NLLB-200 | CC-BY-NC 4.0 | Non-commercial use |
| SeamlessM4T | CC-BY-NC 4.0 | Non-commercial use |
| MarianMT | Apache 2.0 | Commercial OK |
| XTTS-v2 | Coqui Public License | Non-commercial |
| Edge-TTS | Free (Microsoft) | Requires internet |
| Kokoro TTS | Apache 2.0 | Commercial OK |
| FFmpeg | LGPL / GPL | |
| rubberband | GPL | Commercial license available |

> **Note:** Most models are non-commercial use only.
> For commercial use, use MarianMT + Kokoro + openai-whisper,
> or switch to paid API alternatives.
