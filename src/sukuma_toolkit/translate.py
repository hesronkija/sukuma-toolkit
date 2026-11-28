"""Sukuma -> Swahili translation with a fine-tuned NLLB model.

NLLB-200 (Meta) translates Swahili but has no Sukuma. ``scripts/train_translator.py``
teaches it Sukuma by adding a ``suk_Latn`` language token and fine-tuning on
Sukuma-Swahili sentence pairs. This module loads such a model and translates.

    >>> t = Translator("models/nllb-suk-swh")              # doctest: +SKIP
    >>> t.translate(["Banhu bose bakabyalagwa na wiyabi."])  # doctest: +SKIP

Needs ``pip install sukuma-toolkit[translate]`` (torch, transformers, sentencepiece).
The toolkit ships no trained model: the only large Sukuma-Swahili parallel text
is copyrighted Bible translations, so a model trained on it stays private.

Where the model comes from, first match wins: the ``model_dir`` argument, the
``$SUKUMA_MT_MODEL`` environment variable, then ``DEFAULT_MODEL``, a *private*
Hugging Face repo. A private repo downloads only for an account that has access
(run ``hf auth login`` once); the download is cached, so it happens once.
``scripts/upload_model.py`` puts a trained model there.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from sukuma_toolkit.normalize import normalize_text

SUKUMA_CODE = "suk_Latn"
SWAHILI_CODE = "swh_Latn"
MODEL_ENV = "SUKUMA_MT_MODEL"
DEFAULT_MODEL = "khakichronicles/nllb-suk-swh-v2"  # private Hugging Face repo (Bible-trained: research use only)


def resolve_model(model_dir: str | Path | None = None) -> str:
    """The model to load: the argument, else $SUKUMA_MT_MODEL, else DEFAULT_MODEL."""
    return str(model_dir or os.environ.get(MODEL_ENV) or DEFAULT_MODEL)


class Translator:
    """Wraps a fine-tuned NLLB checkpoint for batch Sukuma -> Swahili translation."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None, num_beams: int = 4,
                 src_lang: str = SUKUMA_CODE, tgt_lang: str = SWAHILI_CODE) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_dir = resolve_model(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.tokenizer.src_lang = src_lang
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), torch_dtype=dtype).to(self.device).eval()
        self.tgt_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        self.num_beams = num_beams

    def translate(self, texts: Sequence[str], batch_size: int = 16, max_new_tokens: int = 256,
                  no_repeat_ngram_size: int = 3) -> list[str]:
        """Translate ``texts`` in order.

        Without limits the decoder can loop on short inputs ("simama, simama, ..." for a
        two-word sentence). Two guards stop that: no 3-gram may repeat in an output, and
        each batch's output may be at most about twice its longest input (``output_cap``).
        Inputs are batched by length so a short input never inherits a long input's cap.
        """
        import torch

        clean = [normalize_text(t) for t in texts]
        if not clean:
            return []
        lengths = [len(ids) for ids in self.tokenizer(clean, truncation=True, max_length=256)["input_ids"]]
        out = [""] * len(clean)
        for idx in length_batches(lengths, batch_size):
            enc = self.tokenizer([clean[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                                 max_length=256).to(self.device)
            cap = output_cap(max(lengths[i] for i in idx), max_new_tokens)
            with torch.no_grad():
                gen = self.model.generate(**enc, forced_bos_token_id=self.tgt_id, num_beams=self.num_beams,
                                          max_new_tokens=cap, no_repeat_ngram_size=no_repeat_ngram_size)
            for i, s in zip(idx, self.tokenizer.batch_decode(gen, skip_special_tokens=True)):
                out[i] = s.strip()
        return out


def length_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Indices into ``lengths``, shortest first, cut into batches of ``batch_size``."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[s:s + batch_size] for s in range(0, len(order), batch_size)]


def output_cap(input_tokens: int, max_new_tokens: int = 256) -> int:
    """Most tokens to generate for an input of ``input_tokens``: twice it plus 10, capped.

    Twice the input leaves room for a real translation while cutting a runaway loop short.
    """
    return min(max_new_tokens, 2 * input_tokens + 10)
