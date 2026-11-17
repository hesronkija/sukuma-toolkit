"""Website export -> clean speech and translation test sets (scripts/prepare_collected.py)."""

import csv
import math
import shutil
import struct
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_collected as pc  # noqa: E402


def write_wav(path: Path, parts: list[tuple[float, float]], sr: int = 48000) -> None:
    """parts: (seconds, amplitude) segments of a 220 Hz tone; amplitude 0 is silence."""
    frames = bytearray()
    for seconds, amp in parts:
        for i in range(int(seconds * sr)):
            frames += struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / sr)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))


def test_flags():
    assert pc.flags_for(3.0, 1.5, -2.0, 3) == []
    assert pc.flags_for(3.0, 0.0, -91.0, 3) == ["silent"]
    assert pc.flags_for(3.0, 0.1, -20.0, 3) == ["no_speech"]
    assert pc.flags_for(39.8, 30.0, -1.0, 1) == ["hit_cap", "long_for_text"]
    assert pc.flags_for(10.0, 1.0, -1.0, 1) == ["long_silence"]
    assert pc.flags_for(18.0, 13.6, -1.0, 2) == ["long_for_text"]
    assert pc.flags_for(9.0, 8.0, -1.0, 6) == []  # a six-word sentence may take 8 s


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_export_becomes_two_test_sets(tmp_path):
    export = tmp_path / "kisukuma-test"
    (export / "audio").mkdir(parents=True)
    write_wav(export / "audio" / "spk-aaaaaaaaaa_w-01_1.wav", [(1.0, 0), (1.0, 0.5), (1.0, 0)])
    write_wav(export / "audio" / "spk-bbbbbbbbbb_w-01_2.wav", [(2.0, 0)])
    head = ["file", "transcript", "swahili", "speaker", "gender", "age_group", "region", "district", "prompt", "seconds", "time"]
    rows = [
        ["audio/spk-aaaaaaaaaa_w-01_1.wav", " Mīnzī ", "maji", "spk-aaaaaaaaaa", "Female", "", "Mwanza", "", "w-01", "3", "t"],
        ["audio/spk-bbbbbbbbbb_w-01_2.wav", "Minzi", "maji", "spk-bbbbbbbbbb", "", "", "", "", "w-01", "2", "t"],
        ["", "Mayu", "mama", "spk-bbbbbbbbbb", "", "", "", "", "w-05", "", "t"],  # text only
    ]
    with open(export / "recordings.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([head, *rows])

    out = pc.run(export, tmp_path / "collected", tmp_path / "mt")
    m = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
    assert [r["flags"] for r in m] == ["ok", "silent"]
    assert [r["use_for_asr"] for r in m] == ["yes", "no"]
    assert m[0]["sukuma"] == "Mīnzī" and m[0]["sukuma_plain"] == "Minzi" and m[0]["has_diacritics"] == "True"
    assert 0.9 < float(m[0]["kept_s"]) < 1.6  # the two silent seconds are trimmed away
    with wave.open(str(out / m[0]["wav"])) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1

    # Translation test set: all three written answers, audio or not
    mt = list(csv.DictReader(open(tmp_path / "mt" / "test_everyday.tsv", encoding="utf-8"), delimiter="\t"))
    assert [(r["suk"], r["swh"]) for r in mt] == [("Mīnzī", "maji"), ("Minzi", "maji"), ("Mayu", "mama")]

    # The benchmark loader reads only the good clip
    pytest.importorskip("soundfile")
    import omnilingual_smoke_test as o

    clips = o.load_collected(10, tmp_path / "collected")
    assert [c["text"] for c in clips] == ["Mīnzī"] and clips[0]["sample_rate"] == 16000


def test_zip_with_unsafe_path_is_refused(tmp_path):
    import zipfile

    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../evil.txt", "x")
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    with pytest.raises(SystemExit):
        pc.run(z, tmp_path / "out")


def test_translation_eval_scores_the_everyday_set(tmp_path):
    pytest.importorskip("sacrebleu")
    import eval_translator as ev

    data = tmp_path / "mt"
    data.mkdir()
    (data / "test_bible.tsv").write_text("key\tsuk\tswh_suv\tswh_bhn\nR.1.1\ta b\tx y\tx z\n", encoding="utf-8")
    (data / "test_udhr.tsv").write_text("key\tsuk\tswh\n1\tc d\tp q\n", encoding="utf-8")
    without = ev.run(None, data, tmp_path / "r0", translators={"fine-tuned": lambda xs: ["x y"] * len(xs)})
    assert set(without["fine-tuned"]) == {"bible", "udhr"}
    (data / "test_everyday.tsv").write_text("key\tsuk\tswh\nspk_w-01\tMinzi\tmaji\n", encoding="utf-8")
    res = ev.run(None, data, tmp_path / "r1", translators={"fine-tuned": lambda xs: ["maji"] * len(xs)})
    assert res["fine-tuned"]["everyday"]["chrf"] == pytest.approx(100.0)
    report = (tmp_path / "r1" / "translation.md").read_text(encoding="utf-8")
    assert "Everyday chrF++" in report and "1 everyday sentences" in report
    assert (data / "predictions_everyday.tsv").exists()  # speakers' text stays in the data folder
    assert not list((tmp_path / "r1").glob("*everyday*"))
