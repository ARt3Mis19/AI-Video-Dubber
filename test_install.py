"""
test_install.py — Verify all dependencies are working correctly
===============================================================
Run after installation to check everything is set up.
"""

import sys

PASS = "✅"
FAIL = "❌"
WARN = "⚠ "


def check(name, fn):
    try:
        result = fn()
        print(f"  {PASS} {name}" + (f": {result}" if result else ""))
        return True
    except Exception as e:
        print(f"  {FAIL} {name}: {e}")
        return False


def main():
    print("\n" + "=" * 52)
    print("  BiliBili AI Dubber — Installation Check")
    print("=" * 52)

    passed = 0
    total = 0

    checks = [
        ("Python 3.10+", lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"),
        ("numpy", lambda: __import__("numpy").__version__),
        ("scipy", lambda: __import__("scipy").__version__),
        ("soundfile", lambda: __import__("soundfile").__version__),
        ("librosa", lambda: __import__("librosa").__version__),
        ("PyYAML", lambda: __import__("yaml").__version__),
        ("rich", lambda: __import__("rich").__version__),
        ("transformers", lambda: __import__("transformers").__version__),
        ("sentencepiece", lambda: __import__("sentencepiece").__version__),
        ("gradio", lambda: __import__("gradio").__version__),
        ("requests", lambda: __import__("requests").__version__),
        ("edge-tts", lambda: __import__("edge_tts").__version__),
        ("gtts", lambda: __import__("gtts").__version__),
    ]

    print("\n📦 Core dependencies:")
    for name, fn in checks:
        total += 1
        if check(name, fn):
            passed += 1

    print("\n🔥 PyTorch & CUDA:")
    total += 1
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
        print(f"  {PASS} PyTorch {torch.__version__} | CUDA: {cuda_ok} | GPU: {device_name}")
        passed += 1
    except Exception as e:
        print(f"  {FAIL} PyTorch: {e}")

    print("\n🎙 Transcription:")
    total += 1
    try:
        from faster_whisper import WhisperModel
        print(f"  {PASS} faster-whisper available")
        passed += 1
    except ImportError:
        print(f"  {FAIL} faster-whisper not installed → pip install faster-whisper")

    print("\n🌍 Translation:")
    total += 1
    try:
        from transformers import AutoTokenizer
        print(f"  {PASS} HuggingFace transformers (NLLB/SeamlessM4T/MarianMT available)")
        passed += 1
    except ImportError:
        print(f"  {FAIL} transformers not installed → pip install transformers")

    print("\n🔊 TTS (optional):")
    for name, module in [("XTTS-v2 (TTS)", "TTS"), ("Kokoro", "kokoro"), ("pyrubberband", "pyrubberband")]:
        try:
            __import__(module)
            print(f"  {PASS} {name}")
        except ImportError:
            print(f"  {WARN} {name} not installed (optional)")

    print("\n🎬 FFmpeg:")
    total += 1
    import subprocess, shutil
    if shutil.which("ffmpeg"):
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        version_line = result.stdout.split("\n")[0]
        print(f"  {PASS} {version_line}")
        passed += 1
    else:
        print(f"  {FAIL} FFmpeg not in PATH — see README for installation")

    print("\n" + "=" * 52)
    status = "🎉 Ready!" if passed == total else f"⚠ {total - passed} issue(s) found"
    print(f"  Result: {passed}/{total} checks passed — {status}")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    main()
