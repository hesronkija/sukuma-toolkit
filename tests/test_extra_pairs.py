"""Extra non-Bible training pairs: parsing, test-set filtering, and mixing into training."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_extra_pairs as bx  # noqa: E402
import train_translator as tt  # noqa: E402

PAGE = """
<div id="text01" class="columns"><div>cover</div><hr>
<div id="text02" class="columns">
  <div class="column level1-txt def"><h3>
  Nalesebya minz&eacute;.
  </h3></div>
  <div class="column level1-txt l1"><h3>Ninachemsha maji.</h3></div>
  <div class="column level1-txt l2"><h3>I boil some water.</h3></div>
</div>
<hr>
<div id="text03" class="columns">
  <div class="column level2-txt def"><h3>Mootó gowiza.</h3></div>
  <div class="column level2-txt l1"><h3>Moto ni wa ajabu.</h3></div>
</div>
<hr>
"""


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)
    return path


def test_parse_storybook_pairs_each_page_with_its_swahili():
    pairs = bx.parse_storybook(PAGE, "0129")
    assert pairs == [("storybooks.0129.p02", "Nalesebya minzé.", "Ninachemsha maji."),
                     ("storybooks.0129.p03", "Mootó gowiza.", "Moto ni wa ajabu.")]


def test_read_kamusi_skips_unused_and_untranslated_rows(tmp_path):
    path = write_tsv(tmp_path / "k.tsv", ["suk", "swh", "use"], [
        ["Nanogaga sana", "Nimechoka sana.", "TRUE"],
        ["Shitema", "anthrax", "FALSE"],
        ["madelagawiza", "", "TRUE"],
    ])
    assert bx.read_kamusi(path) == [("kamusi.1", "Nanogaga sana", "Nimechoka sana.")]


def test_clean_drops_pairs_that_touch_a_test_set_on_either_side(tmp_path):
    write_tsv(tmp_path / "test_everyday.tsv", ["key", "suk", "swh"], [["e1", "Shilewa", "Chakula"]])
    test_texts = bx.held_out(tmp_path)
    pairs = [("a", "shilewa", "chakula"),            # same Sukuma as a test answer
             ("b", "Ndiya", "CHAKULA!"),              # same Swahili, other case and punctuation
             ("c", "Nanogaga sana", "Nimechoka sana."),
             ("d", "Nanogaga  sana", "Nimechoka sana.")]  # repeat of c
    kept, dropped = bx.clean(pairs, test_texts)
    assert dropped == 2
    assert kept == [("c", "Nanogaga sana", "Nimechoka sana.")]


def test_key_of_ignores_diacritics_case_and_punctuation():
    assert bx.key_of("Nalīnayega iyene!") == bx.key_of("nalinayega  iyene")


def test_with_extra_repeats_each_extra_pair_and_keeps_the_bible_rows(tmp_path):
    extra = write_tsv(tmp_path / "extra.tsv", ["key", "suk", "swh"], [["k1", "Naloga", "Ninaoga."]])
    bible = [{"key": f"GEN.1.{i}", "suk": f"s{i}", "swh": f"w{i}"} for i in range(5)]
    rows = tt.with_extra(bible, [extra], repeat=3)
    assert len(rows) == 8
    assert sum(r["suk"] == "Naloga" for r in rows) == 3
    assert all(b in rows for b in bible)


def test_split_everyday_keeps_each_prompt_on_one_side_and_is_repeatable(tmp_path):
    rows = [[f"spk-a_p{i}", f"suk {i}", f"Swahili prompt {i // 2}."] for i in range(40)]  # 2 answers per prompt
    rows.append(["spk-b_copy", "Lete chumvi.", "Lete chumvi."])  # prompt copied back: dropped
    write_tsv(tmp_path / "test_everyday.tsv", ["key", "suk", "swh"], rows)
    train = bx.split_everyday(tmp_path, 0.5)
    with (tmp_path / "test_everyday.tsv").open(encoding="utf-8") as f:
        test = list(csv.DictReader(f, delimiter="\t"))
    assert len(train) + len(test) == 40
    assert 0 < len(train) < 40
    assert not {r[2] for r in train} & {r["swh"] for r in test}
    assert (tmp_path / "test_everyday_all.tsv").exists()
    assert bx.split_everyday(tmp_path, 0.5) == train  # same split on a second run
