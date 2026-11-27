#!/usr/bin/env python3
"""Turn a Kisukuma website export into a clean, checked speech + text set.

    python scripts/prepare_collected.py ~/Downloads/kisukuma-2026-11-17.zip

The export (admin page, "Download everything") holds recordings.csv and
audio/*.webm|m4a. For every answer this writes:

- a 16 kHz mono WAV with leading and trailing silence trimmed. Converting also
  repairs browser recordings whose timestamps jump (Chrome sometimes stamps the
  first packet at 0 and the rest minutes later);
- one manifest row with the Swahili prompt, the Sukuma text (normalized, plus
  a plain form without diacritics) and quality flags.

Flags: ``silent`` (no sound reached the microphone), ``no_speech`` (sound but
under 0.3 s above the noise floor), ``hit_cap`` (recording ran into the 40 s
limit, usually a forgotten Stop), ``long_silence`` (over 70% of the clip was
silence before trimming), ``long_for_text`` (far more speech than the written
answer needs, so the audio probably does not match the text). A clip with no
flags is ``ok``.

Two test sets come out of it, ready for the benchmark scripts:

- speech: rows with ``use_for_asr = yes`` in manifest.csv (clear speech that
  matches the text). ``--dataset everyday`` in whisper_baseline.py and
  omnilingual_smoke_test.py reads them;
- translation: data/raw/mt/test_everyday.tsv, every written answer paired with
  its Swahili prompt. eval_translator.py scores it when the file exists.

These are test data. To train on part of them, use
scripts/build_extra_pairs.py --everyday-train-share, which moves whole prompts
to training and keeps the rest as the test; never train on the test half.

Writes to data/collected/<export name>/ (git-ignored: these are people's
voices; publish only with their consent and your instructor's approval).
Needs ffmpeg on PATH; no Python packages beyond this toolkit.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sukuma_toolkit.normalize import detect_diacritics, normalize_text, strip_diacritics  # noqa: E402

CAP_SECONDS = 40.0
SILENT_DB = -35.0      # max volume below this: nothing was recorded
TRIM_DB = "-40dB"      # silence threshold for trimming
PAD = 0.15             # seconds of silence kept at each end after trimming


def ffmpeg(*args: str) -> str:
    out = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", *args], capture_output=True, text=True)
    return out.stderr


def seconds(stderr: str) -> float:
    t = re.findall(r"time=(\d+):(\d+):([\d.]+)", stderr)
    if not t:
        return 0.0
    h, m, s = t[-1]
    return int(h) * 3600 + int(m) * 60 + float(s)


def max_volume(path: Path) -> float:
    m = re.search(r"max_volume: (-?[\d.]+) dB", ffmpeg("-i", str(path), "-af", "volumedetect", "-f", "null", "-"))
    return float(m.group(1)) if m else -99.0


def flags_for(total: float, speech: float, peak: float, words: int) -> list[str]:
    flags = []
    if peak < SILENT_DB:
        flags.append("silent")
    elif speech < 0.3:
        flags.append("no_speech")
    if total >= CAP_SECONDS - 0.5:
        flags.append("hit_cap")
    if total > 4 and peak >= SILENT_DB and speech / total < 0.3:
        flags.append("long_silence")
    if speech > max(6.0, 2.5 * words):  # nobody needs 6 s for one word
        flags.append("long_for_text")
    return flags


BAD_FOR_ASR = {"silent", "no_speech", "hit_cap", "long_for_text"}


def prepare_clip(src: Path, dst: Path, words: int = 1) -> dict:
    """Convert to clean 16 kHz mono WAV, trim the ends, measure."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.wav"
        ffmpeg("-y", "-fflags", "+genpts", "-i", str(src), "-ac", "1", "-ar", "16000", str(raw))
        total = seconds(ffmpeg("-i", str(raw), "-f", "null", "-"))
        peak = max_volume(raw)
        # Speech time: everything left after removing all silences longer than 0.3 s
        speech = seconds(ffmpeg("-i", str(raw), "-af",
                                f"silenceremove=start_periods=1:start_threshold={TRIM_DB}:"
                                f"stop_periods=-1:stop_threshold={TRIM_DB}:stop_duration=0.3",
                                "-f", "null", "-"))
        trim = (f"silenceremove=start_periods=1:start_threshold={TRIM_DB}:start_silence={PAD},"
                f"areverse,silenceremove=start_periods=1:start_threshold={TRIM_DB}:start_silence={PAD},areverse")
        if peak >= SILENT_DB:
            ffmpeg("-y", "-i", str(raw), "-af", trim, "-c:a", "pcm_s16le", str(dst))
        else:
            shutil.copy(raw, dst)
        kept = seconds(ffmpeg("-i", str(dst), "-f", "null", "-"))
    flags = flags_for(total, speech, peak, words)
    return {"recorded_s": round(total, 2), "speech_s": round(speech, 2), "kept_s": round(kept, 2),
            "peak_db": peak, "flags": " ".join(flags) or "ok",
            "use_for_asr": "no" if BAD_FOR_ASR & set(flags) else "yes"}


def run(export: Path, out_root: Path, mt_dir: Path | None = None) -> Path:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required (brew install ffmpeg)")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        if export.suffix == ".zip":
            with zipfile.ZipFile(export) as z:
                for name in z.namelist():  # refuse anything that would land outside the folder
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise SystemExit(f"unsafe path in zip: {name}")
                z.extractall(src)
        else:
            src = export
        name = export.stem
        out = out_root / name
        (out / "wav").mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(open(src / "recordings.csv", encoding="utf-8-sig")))
        manifest = []
        for r in rows:
            if not r.get("file"):
                continue
            audio = src / r["file"]
            if not audio.exists():
                print(f"missing audio: {r['file']}", file=sys.stderr)
                continue
            wav = Path(r["file"]).with_suffix(".wav").name
            text = normalize_text(r["transcript"])
            info = prepare_clip(audio, out / "wav" / wav, len(text.split()))
            manifest.append({
                "wav": f"wav/{wav}", "speaker": r["speaker"], "prompt": r["prompt"],
                "swahili": normalize_text(r["swahili"]), "sukuma": text, "sukuma_plain": strip_diacritics(text),
                "has_diacritics": detect_diacritics(text), "gender": r["gender"], "age_group": r["age_group"],
                "region": r["region"], **info,
            })
            print(f"{wav[:44]:44} {info['flags']:>18}  {info['recorded_s']:5.1f}s -> {info['kept_s']:4.1f}s")
    fields = list(manifest[0])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest)
    write_report(manifest, out)
    write_mt_test(rows, out, mt_dir)
    return out


def write_mt_test(rows: list[dict], out: Path, mt_dir: Path | None) -> None:
    """Every written answer (audio or not) as a Sukuma -> Swahili test pair."""
    pairs, seen = [], set()
    for r in rows:
        suk, swh = normalize_text(r["transcript"]), normalize_text(r["swahili"])
        if not suk or (suk, swh) in seen:
            continue
        seen.add((suk, swh))
        pairs.append([f"{r['speaker']}_{r['prompt']}", suk, swh])
    targets = [out / "mt_test_everyday.tsv"] + ([mt_dir / "test_everyday.tsv"] if mt_dir else [])
    for t in targets:
        t.parent.mkdir(parents=True, exist_ok=True)
        with open(t, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["key", "suk", "swh"])
            w.writerows(pairs)
    print(f"{len(pairs)} translation test pairs -> {targets[-1]}")


def write_report(m: list[dict], out: Path) -> None:
    ok = [r for r in m if r["use_for_asr"] == "yes"]
    speakers = sorted({r["speaker"] for r in m})
    lines = [f"# Collected data check: {out.name}", "",
             f"{len(m)} answers from {len(speakers)} speakers. "
             f"{len(ok)} clips are good for the speech test set "
             f"({sum(r['kept_s'] for r in ok) / 60:.1f} minutes after trimming).", "",
             "| Speaker | Clips | Good | Silent | No speech | Hit 40 s cap | Too long for the text | Writes diacritics |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in speakers:
        L = [r for r in m if r["speaker"] == s]
        c = lambda flag: sum(flag in r["flags"].split() for r in L)  # noqa: E731
        lines.append(f"| {s} | {len(L)} | {sum(r in ok for r in L)} | {c('silent')} | {c('no_speech')} | "
                     f"{c('hit_cap')} | {c('long_for_text')} | "
                     f"{sum(r['has_diacritics'] for r in L)}/{len(L)} |")
    lines += ["", "Flags: `silent` = nothing reached the microphone; `no_speech` = sound but almost no speech; "
              "`hit_cap` = ran into the 40 s limit (Stop not pressed); `long_for_text` = far more speech than the written "
              "answer needs; `long_silence` = mostly silence before trimming (still good once trimmed). "
              "Trimmed WAVs are in `wav/`, one row per answer in `manifest.csv`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"answers": len(m), "speakers": len(speakers), "usable": len(ok),
                                                 "usable_minutes": round(sum(r["kept_s"] for r in ok) / 60, 2)}, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="the downloaded .zip (or its unzipped folder)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "collected")
    ap.add_argument("--mt-dir", type=Path, default=ROOT / "data" / "raw" / "mt", help="where test_everyday.tsv goes")
    args = ap.parse_args(argv)
    out = run(args.export.expanduser(), args.out, args.mt_dir)
    print(f"\nWrote {out}/manifest.csv, report.md and wav/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
