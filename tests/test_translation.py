"""Tests for the Sukuma -> Swahili translation data, evaluation and CLI wiring (no model downloads)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_mt_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_split_by_book():
    mod = _load("build_translation_data")
    assert mod.split_of("RUT.1.1") == "test" and mod.split_of("TIT.2.3") == "dev" and mod.split_of("GEN.1.1") == "train"


def test_split_pairs_keeps_test_books_out_of_training():
    mod = _load("build_translation_data")
    src = mod.TEST_SOURCE_VERSION
    pairs = {
        (src, 164): [("GEN.1.1", "a", "A"), ("RUT.1.1", "r", "R-suv"), ("TIT.1.1", "t", "T")],
        (src, 74): [("GEN.1.1", "a", "A2"), ("RUT.1.1", "r", "R-bhn")],
        (1512, 164): [("GEN.1.1", "a", "A"), ("JAS.1.1", "j-other", "J")],  # duplicate pair; test verse, wrong source
    }
    out = mod.split_pairs(pairs)
    assert sorted(out["train"]) == [("GEN.1.1", "a", "A"), ("GEN.1.1", "a", "A2")]
    assert out["dev"] == [("TIT.1.1", "t", "T")]
    assert out["test"] == [("RUT.1.1", "r", "R-suv", "R-bhn")]  # JAS has no source-version text and is dropped
    assert all(not mod.split_of(k) == "test" for k, *_ in out["train"])


def test_udhr_pairs_align_all_30_articles():
    mod = _load("build_translation_data")
    pairs = mod.udhr_pairs(ROOT / "data" / "open" / "udhr")
    assert len(pairs) == 30 and pairs[0][0].startswith("UDHR.")
    assert all(suk and swh and suk != swh for _, suk, swh in pairs)


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def test_eval_translator_with_fake_systems(tmp_path):
    pytest.importorskip("sacrebleu")
    mod = _load("eval_translator")
    data = tmp_path / "mt"
    data.mkdir()
    _write(data / "test_bible.tsv", ["key", "suk", "swh_suv", "swh_bhn"],
           [["RUT.1.1", "Yesu akayomba", "Yesu akasema", "Yesu alisema"]])
    _write(data / "test_udhr.tsv", ["key", "suk", "swh"], [["UDHR.1", "Banhu bose", "Watu wote"]])
    perfect = {"Yesu akayomba": "Yesu akasema", "Banhu bose": "Watu wote"}
    res = mod.run(None, data, tmp_path / "reports",
                  translators={"copy": lambda xs: list(xs), "fine-tuned": lambda xs: [perfect[x] for x in xs]})
    assert res["fine-tuned"]["bible"]["chrf"] == pytest.approx(100.0)
    assert res["copy"]["udhr"]["chrf"] < 50
    md = (tmp_path / "reports" / "translation.md").read_text(encoding="utf-8")
    assert "fine-tuned on Sukuma (ours)" in md
    samples = list(csv.reader((tmp_path / "reports" / "translation_udhr_samples.tsv").open(encoding="utf-8"),
                              delimiter="\t"))
    assert samples[1] == ["UDHR.1", "Banhu bose", "Watu wote", "Watu wote"]
    assert (data / "predictions_bible.tsv").exists()  # Bible outputs stay under data/raw (gitignored)


def test_eval_translator_puts_an_earlier_model_in_its_own_row(tmp_path):
    pytest.importorskip("sacrebleu")
    mod = _load("eval_translator")
    data = tmp_path / "mt"
    data.mkdir()
    _write(data / "test_bible.tsv", ["key", "suk", "swh_suv", "swh_bhn"],
           [["RUT.1.1", "Yesu akayomba", "Yesu akasema", "Yesu alisema"]])
    _write(data / "test_udhr.tsv", ["key", "suk", "swh"], [["UDHR.1", "Banhu bose", "Watu wote"]])
    _write(data / "test_everyday.tsv", ["key", "suk", "swh"], [["spk-a_p1", "Nanogaga sana", "Nimechoka sana."]])
    perfect = {"Yesu akayomba": "Yesu akasema", "Banhu bose": "Watu wote", "Nanogaga sana": "Nimechoka sana."}
    res = mod.run(None, data, tmp_path / "reports",
                  translators={"earlier": lambda xs: list(xs), "fine-tuned": lambda xs: [perfect[x] for x in xs]})
    assert res["fine-tuned"]["everyday"]["chrf"] > res["earlier"]["everyday"]["chrf"]
    md = (tmp_path / "reports" / "translation.md").read_text(encoding="utf-8")
    assert "earlier model" in md and "Everyday chrF++" in md
    rows = list(csv.reader((data / "predictions_everyday.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert rows[0][-1] == "fine-tuned_output"  # predictions come from the new model, not the earlier one


def test_cli_translate_without_model_explains(monkeypatch, capsys):
    from sukuma_toolkit import cli

    monkeypatch.setenv("SUKUMA_MT_MODEL", "/nonexistent/sukuma-model")  # never touch the network in tests
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("Banhu bose\n"))
    with pytest.raises(SystemExit) as e:
        cli.main(["translate"])
    assert "translate" in str(e.value) or "model" in str(e.value)


def test_length_batches_cover_every_input_once_shortest_first():
    from sukuma_toolkit.translate import length_batches
    batches = length_batches([9, 2, 30, 4, 2], batch_size=2)
    assert batches == [[1, 4], [3, 0], [2]]
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4]


def test_output_cap_scales_with_input_and_respects_the_ceiling():
    from sukuma_toolkit.translate import output_cap
    assert output_cap(4) == 18  # a one-word input can't loop for 256 tokens
    assert output_cap(200) == 256
    assert output_cap(50, max_new_tokens=64) == 64


def test_translate_keeps_order_and_passes_loop_guards():
    torch = pytest.importorskip("torch")
    from sukuma_toolkit.translate import Translator, output_cap

    class Enc(dict):
        def to(self, device):
            return self

    class FakeTokenizer:  # one token per word, plus an end token
        def __call__(self, texts, return_tensors=None, **_):
            ids = [[1] * len(t.split()) + [2] for t in texts]
            if return_tensors is None:
                return {"input_ids": ids}
            self.last = list(texts)
            width = max(map(len, ids))
            return Enc(input_ids=torch.tensor([row + [0] * (width - len(row)) for row in ids]))

        def batch_decode(self, gen, skip_special_tokens=True):
            return [f" out:{t} " for t in self.last]

    calls = []

    class FakeModel:
        def generate(self, **kw):
            calls.append(kw)
            return kw["input_ids"]

    t = Translator.__new__(Translator)  # skip loading a real model
    t.tokenizer, t.model, t.device, t.tgt_id, t.num_beams = FakeTokenizer(), FakeModel(), "cpu", 7, 4
    texts = ["a long sentence with many words in it", "short", "two words"]
    assert t.translate(texts, batch_size=2) == [f"out:{x}" for x in texts]  # original order restored
    assert [c["max_new_tokens"] for c in calls] == [output_cap(3), output_cap(9)]  # short batch, then long
    assert all(c["no_repeat_ngram_size"] == 3 and c["forced_bos_token_id"] == 7 for c in calls)
    assert t.translate([]) == []


class _FakeTranslator:
    def __init__(self, model_dir=None, num_beams=4):
        pass

    def translate(self, texts):
        return [f"swh:{x}" for x in texts]


def _fake(monkeypatch):
    monkeypatch.setattr("sukuma_toolkit.translate.Translator", _FakeTranslator)


def test_cli_tr_alias_translates_words_as_one_sentence(monkeypatch, capsys):
    from sukuma_toolkit import cli

    _fake(monkeypatch)
    assert cli.main(["tr", "Nalija", "kaya"]) == 0
    assert capsys.readouterr().out == "swh:Nalija kaya\n"


def test_cli_translate_reads_a_file(monkeypatch, capsys, tmp_path):
    from sukuma_toolkit import cli

    _fake(monkeypatch)
    f = tmp_path / "in.txt"
    f.write_text("Nalija kaya\n\nOlyaga?\n", encoding="utf-8")
    assert cli.main(["translate", str(f)]) == 0
    assert capsys.readouterr().out == "swh:Nalija kaya\n\nswh:Olyaga?\n"


def test_cli_translate_reads_piped_stdin(monkeypatch, capsys):
    from sukuma_toolkit import cli

    _fake(monkeypatch)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("Olyaga?\n"))
    assert cli.main(["tr"]) == 0
    assert capsys.readouterr().out == "swh:Olyaga?\n"


def test_cli_translate_interactive_until_empty_line(monkeypatch, capsys):
    from sukuma_toolkit import cli

    _fake(monkeypatch)

    class Tty(__import__("io").StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", Tty("Nalija kaya\nOlyaga?\n\nnot read\n"))
    assert cli.main(["tr"]) == 0
    out = capsys.readouterr().out
    assert "Swahili > swh:Nalija kaya" in out and "Swahili > swh:Olyaga?" in out and "not read" not in out


def test_model_resolution_order(monkeypatch):
    from sukuma_toolkit.translate import DEFAULT_MODEL, resolve_model

    monkeypatch.delenv("SUKUMA_MT_MODEL", raising=False)
    assert resolve_model() == DEFAULT_MODEL
    monkeypatch.setenv("SUKUMA_MT_MODEL", "models/local")
    assert resolve_model() == "models/local"
    assert resolve_model("other") == "other"


def test_cli_explains_private_model_when_download_fails(monkeypatch):
    from sukuma_toolkit import cli

    class NoAccess:
        def __init__(self, model_dir=None, num_beams=4):
            raise OSError("401 Unauthorized")

    monkeypatch.delenv("SUKUMA_MT_MODEL", raising=False)
    monkeypatch.setattr("sukuma_toolkit.translate.Translator", NoAccess)
    with pytest.raises(SystemExit) as e:
        cli.main(["tr", "Nalija kaya"])
    assert "hf auth login" in str(e.value) and "khakichronicles/nllb-suk-swh-v2" in str(e.value)
