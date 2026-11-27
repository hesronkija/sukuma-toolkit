#!/usr/bin/env python3
"""Build extra, non-Bible Sukuma -> Swahili training pairs.

    python scripts/build_extra_pairs.py --kamusi data/raw/mt/kamusi_reviewed.tsv

Two small sources of everyday language, so the model sees short, non-Bible
inputs (the Bible teaches it to answer one word with a whole verse):

  storybooks  The Kisukuma stories of Global Storybooks Tanzania (from the
              African Storybook), with Swahili and English for every page.
              CC BY 3.0 / CC BY-NC 3.0: credit the authors and translators,
              research use. Fetched from github.com/global-asp/storybooks-tanzania.
  kamusi      Phrases and words from the Nukta Kamusi Kisukuma dictionary
              (kamusi.nukta.co.tz), as reviewed by hand: a TSV with the
              columns suk, swh and use (TRUE/FALSE). Its license is not
              stated, so it stays local.

  everyday    With --everyday-train-share, part of the website answers
              (data/raw/mt/test_everyday.tsv, from prepare_collected.py) moves
              to training. The split goes by Swahili prompt, so no prompt is in
              both halves, and is the same on every run. The full set is kept
              as test_everyday_all.tsv; test_everyday.tsv keeps the test half.

Any pair whose Sukuma or Swahili also appears in a test set is dropped, so
the scores stay honest. Writes data/raw/mt/extra_pairs.tsv (gitignored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sukuma_toolkit.normalize import normalize_text, strip_diacritics  # noqa: E402

STORYBOOKS_RAW = "https://raw.githubusercontent.com/global-asp/storybooks-tanzania/master/stories/suk/{id}/index.html"
STORYBOOK_IDS = ("0008", "0067", "0129", "0302")
TEST_FILES = ("test_bible.tsv", "test_udhr.tsv", "test_everyday.tsv")


def parse_storybook(page: str, story_id: str) -> list[tuple[str, str, str]]:
    """(key, Sukuma, Swahili) for every page of a Storybooks Tanzania story."""
    def text(block: str, cls: str) -> str:
        m = re.search(rf'level\d-txt {cls}"><h3>(.*?)</h3>', block, re.S)
        return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).split()) if m else ""

    pairs = []
    for m in re.finditer(r'<div id="text(\d+)" class="columns">(.*?)<hr>', page, re.S):
        suk, swh = text(m.group(2), "def"), text(m.group(2), "l1")
        if suk and swh:
            pairs.append((f"storybooks.{story_id}.p{m.group(1)}", suk, swh))
    return pairs


def fetch_storybooks(ids: tuple[str, ...] = STORYBOOK_IDS) -> list[tuple[str, str, str]]:
    pairs = []
    for story_id in ids:
        with urllib.request.urlopen(STORYBOOKS_RAW.format(id=story_id), timeout=30) as r:
            pairs += parse_storybook(r.read().decode("utf-8"), story_id)
    return pairs


def read_kamusi(path: Path) -> list[tuple[str, str, str]]:
    """Reviewed dictionary pairs: rows marked use=FALSE, or with no Swahili, are left out."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [(f"kamusi.{i}", r["suk"].strip(), r["swh"].strip()) for i, r in enumerate(rows, 1)
            if r["suk"].strip() and r["swh"].strip() and r.get("use", "TRUE").strip().upper() != "FALSE"]


def split_everyday(data_dir: Path, train_share: float) -> list[tuple[str, str, str]]:
    """Move ``train_share`` of the website prompts to training; return those pairs.

    Rewrites test_everyday.tsv with the rest. Reads test_everyday_all.tsv when it
    exists, so running this twice gives the same split.
    """
    full, test = data_dir / "test_everyday_all.tsv", data_dir / "test_everyday.tsv"
    if not full.exists():
        if not test.exists():
            return []
        full.write_bytes(test.read_bytes())
    with full.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if key_of(r["suk"]) != key_of(r["swh"])]
    def to_train(r: dict) -> bool:
        h = int(hashlib.sha256(key_of(r["swh"]).encode("utf-8")).hexdigest()[:8], 16)
        return h / 0xFFFFFFFF < train_share
    train = [(f"everyday.{r['key']}", r["suk"], r["swh"]) for r in rows if to_train(r)]
    with test.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["key", "suk", "swh"])
        w.writerows([(r["key"], r["suk"], r["swh"]) for r in rows if not to_train(r)])
    print(f"everyday: {len(train)} pairs to training, {len(rows) - len(train)} kept as test")
    return train


def key_of(text: str) -> str:
    """Compare texts ignoring case, diacritics, punctuation and spacing."""
    return " ".join(re.sub(r"[^\w' ]", " ", strip_diacritics(normalize_text(text)).lower()).split())


def held_out(data_dir: Path) -> set[str]:
    """Every Sukuma and Swahili text in the test sets that exist."""
    csv.field_size_limit(sys.maxsize)
    seen = set()
    for name in TEST_FILES:
        path = data_dir / name
        if path.exists():
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    seen |= {key_of(v) for k, v in row.items() if k != "key" and v}
    return seen


def clean(pairs: list[tuple[str, str, str]], test_texts: set[str]) -> tuple[list[tuple[str, str, str]], int]:
    """Normalize, drop pairs that touch a test set, and drop exact repeats."""
    out, seen, dropped = [], set(), 0
    for key, suk, swh in pairs:
        suk, swh = normalize_text(suk), normalize_text(swh)
        if key_of(suk) in test_texts or key_of(swh) in test_texts:
            dropped += 1
            continue
        if (key_of(suk), key_of(swh)) not in seen:
            seen.add((key_of(suk), key_of(swh)))
            out.append((key, suk, swh))
    return out, dropped


def run(out: Path, kamusi: Path | None, data_dir: Path, storybooks: bool = True,
        everyday_train_share: float = 0.0) -> dict[str, int]:
    everyday = split_everyday(data_dir, everyday_train_share) if everyday_train_share > 0 else []
    pairs = fetch_storybooks() if storybooks else []
    n_story = len(pairs)
    n_kamusi = 0
    if kamusi:
        k = read_kamusi(kamusi)
        n_kamusi = len(k)
        pairs += k
    pairs += everyday
    kept, dropped = clean(pairs, held_out(data_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["key", "suk", "swh"])
        w.writerows(kept)
    counts = {"storybooks": n_story, "kamusi": n_kamusi, "everyday": len(everyday), "dropped_as_test": dropped,
              "kept": len(kept)}
    print(counts)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamusi", type=Path, help="reviewed dictionary TSV (suk, swh, use)")
    ap.add_argument("--no-storybooks", action="store_true", help="skip the Storybooks download")
    ap.add_argument("--everyday-train-share", type=float, default=0.0,
                    help="share of website prompts to move from test to training (e.g. 0.5)")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "mt", help="where the test sets are")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "mt" / "extra_pairs.tsv")
    args = ap.parse_args(argv)
    run(args.out, args.kamusi, args.data, storybooks=not args.no_storybooks,
        everyday_train_share=args.everyday_train_share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
