"""
modules/translation.py — Chinese text → English text
=====================================================
Multiple translation backends, ranked by quality:

1. NLLB-200 (facebook/nllb-200-distilled-1.3B)
   → Best open-source quality for Chinese→English
   → 1.3B distilled is fast, 3.3B is more accurate
   → Runs comfortably on RTX 6000 Ada

2. SeamlessM4T-v2-large (facebook/seamless-m4t-v2-large)
   → Highest quality, speech-aware model
   → Can also do direct speech translation
   → Needs ~8GB VRAM for text-only mode

3. MarianMT / Opus-MT (Helsinki-NLP/opus-mt-zh-en)
   → Fastest, lightest, but lower quality
   → Good fallback when speed matters

4. LLM translation (Qwen via Ollama or OpenAI API)
   → Best possible quality for natural phrasing
   → Requires Ollama running locally or API key
   → Slowest option, best for "YouTube quality"

Recommendation for your RTX 6000 Ada:
  → Use NLLB 1.3B for fast processing
  → Use LLM (Qwen 7B via Ollama) for best quality
"""

import re
from typing import List, TYPE_CHECKING
from modules.logger import setup_logger

if TYPE_CHECKING:
    from modules.pipeline import Segment
    from rich.progress import Progress

logger = setup_logger("translation")


class Translator:
    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        logger.info(f"Translator configured | model={config.get('model')} device={device}")

    def _load_model(self):
        if self._model is not None or self._pipeline is not None:
            return

        model_type = self.config.get("model", "nllb")

        if model_type == "nllb":
            self._load_nllb()
        elif model_type == "seamless":
            self._load_seamless()
        elif model_type in ("marian", "opus-mt"):
            self._load_marian()
        elif model_type == "llm":
            pass  # LLM uses HTTP requests, no model to load
        else:
            raise ValueError(f"Unknown translation model: {model_type}")

    def _load_nllb(self):
        """
        NLLB-200: No Language Left Behind
        Supports 200 languages with high quality.
        distilled-1.3B is the best speed/quality tradeoff.
        """
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch

        model_name = self.config.get("nllb_model", "facebook/nllb-200-distilled-1.3B")
        logger.info(f"Loading NLLB model: {model_name}...")

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self._model_type = "nllb"
        logger.info("NLLB loaded ✓")

    def _load_seamless(self):
        """
        SeamlessM4T v2: Facebook's best multilingual model.
        Higher quality than NLLB but slower.
        """
        from transformers import AutoProcessor, SeamlessM4Tv2Model
        import torch

        model_name = self.config.get("seamless_model", "facebook/seamless-m4t-v2-large")
        logger.info(f"Loading SeamlessM4T: {model_name}...")

        self._tokenizer = AutoProcessor.from_pretrained(model_name)
        self._model = SeamlessM4Tv2Model.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self._model_type = "seamless"
        logger.info("SeamlessM4T loaded ✓")

    def _load_marian(self):
        """
        MarianMT: Fast, small, lower quality.
        Good for testing the pipeline quickly.
        """
        from transformers import MarianMTModel, MarianTokenizer

        model_name = self.config.get("marian_model", "Helsinki-NLP/opus-mt-zh-en")
        logger.info(f"Loading MarianMT: {model_name}...")
        self._tokenizer = MarianTokenizer.from_pretrained(model_name)
        self._model = MarianMTModel.from_pretrained(model_name).to(self.device)
        self._model_type = "marian"
        logger.info("MarianMT loaded ✓")

    def translate_segments(
        self,
        segments: List["Segment"],
        progress=None,
        task_id=None
    ) -> List["Segment"]:
        """
        Translate all segments. Batches multiple segments together
        for efficiency on transformer models.
        """
        model_type = self.config.get("model", "nllb")

        if model_type == "llm":
            return self._translate_with_llm(segments, progress, task_id)

        self._load_model()
        batch_size = self.config.get("batch_size", 32)
        texts = [seg.zh_text for seg in segments]

        translated = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_translations = self._translate_batch(batch)
            translated.extend(batch_translations)
            if progress and task_id is not None:
                progress.advance(task_id, len(batch))

        for seg, en_text in zip(segments, translated):
            seg.en_text = self._postprocess(en_text)

        return segments

    def _translate_batch(self, texts: List[str]) -> List[str]:
        """Batch translate a list of Chinese strings to English."""
        import torch

        model_type = getattr(self, "_model_type", "nllb")

        if model_type == "nllb":
            src_lang = self.config.get("source_lang", "zho_Hans")
            tgt_lang = self.config.get("target_lang", "eng_Latn")
            self._tokenizer.src_lang = src_lang

            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.get("max_length", 512)
            ).to(self.device)

            forced_bos = self._tokenizer.convert_tokens_to_ids(tgt_lang)
            if forced_bos == self._tokenizer.unk_token_id:
                raise ValueError(
                    f"Unknown NLLB language code: '{tgt_lang}'. "
                    f"Check 'target_lang' in config.yaml (should be e.g. 'eng_Latn')."
                )
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=512,
                    num_beams=4,
                    early_stopping=True,
                )

            return self._tokenizer.batch_decode(outputs, skip_special_tokens=True)

        elif model_type == "seamless":
            src_lang = "cmn"   # Mandarin Chinese code for Seamless
            tgt_lang = "eng"

            inputs = self._tokenizer(
                text=texts,
                src_lang=src_lang,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    tgt_lang=tgt_lang,
                    generate_speech=False,  # text-only output
                )
            return self._tokenizer.batch_decode(
                outputs.sequences, skip_special_tokens=True
            )

        elif model_type == "marian":
            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)

            with torch.no_grad():
                translated_tokens = self._model.generate(**inputs)

            return self._tokenizer.batch_decode(
                translated_tokens, skip_special_tokens=True
            )

        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _translate_with_llm(
        self,
        segments: List["Segment"],
        progress=None,
        task_id=None
    ) -> List["Segment"]:
        """
        Use a local LLM (via Ollama) for highest-quality translation.
        Qwen 2.5 7B is excellent for Chinese→English.

        This processes segments in batches to give the LLM enough
        context to maintain consistency across sentences.
        """
        import requests
        import json

        api_url = self.config.get("llm_api", "http://localhost:11434")
        model = self.config.get("llm_model", "qwen2.5:7b")
        batch_size = 10  # send 10 segments at a time for context

        def call_ollama(texts: List[str]) -> List[str]:
            # Format as numbered list so LLM can return them in order
            numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
            prompt = (
                "You are a professional Chinese-to-English translator specializing in "
                "natural, colloquial speech. Translate each numbered Chinese sentence to "
                "fluent, natural English. Keep the same numbered format. Do not add "
                "explanations. Preserve the speaker's tone and emotion.\n\n"
                f"{numbered}"
            )

            response = requests.post(
                f"{api_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=120
            )
            response.raise_for_status()
            result_text = response.json()["response"]

            # Parse numbered responses back out
            lines = result_text.strip().split("\n")
            translations = {}
            for line in lines:
                match = re.match(r"^(\d+)\.\s+(.+)$", line.strip())
                if match:
                    idx = int(match.group(1)) - 1
                    translations[idx] = match.group(2)

            # Fill in any missing translations with a fallback
            return [translations.get(i, texts[i]) for i in range(len(texts))]

        texts = [seg.zh_text for seg in segments]
        all_translations = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                batch_translations = call_ollama(batch)
            except Exception as e:
                logger.warning(f"LLM translation failed for batch {i}: {e}, falling back to input")
                batch_translations = batch  # fallback: use original text

            all_translations.extend(batch_translations)
            if progress and task_id is not None:
                progress.advance(task_id, len(batch))

        for seg, en_text in zip(segments, all_translations):
            seg.en_text = self._postprocess(en_text)

        return segments

    def _postprocess(self, text: str) -> str:
        """
        Clean up translation artifacts:
        - Remove extra whitespace
        - Fix common punctuation issues
        - Ensure sentence ends with punctuation
        """
        if not text:
            return text

        text = text.strip()
        # Collapse multiple spaces
        text = re.sub(r"\s{2,}", " ", text)
        # Remove leading/trailing quotes that appear from translation artifacts
        text = text.strip('"\'')
        # Ensure sentence ends with punctuation for natural TTS
        if text and text[-1] not in ".!?,;:":
            text += "."
        return text

    def unload(self):
        """Free VRAM after translation is complete."""
        del self._model, self._tokenizer
        self._model = self._tokenizer = None
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("Translation model unloaded, VRAM freed")