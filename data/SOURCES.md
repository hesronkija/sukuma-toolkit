# Sukuma data sources

Every public Sukuma (`suk`, Glottolog `suku1261`) data source found, as of
2026-10-02 (non-Bible translation sources added 2026-11-27). `data/catalog.json` holds the same information in machine-readable
form and drives `scripts/fetch_data.py` and `scripts/build_open_data.py`.

**How to get each source**

- **In repo:** already committed under `data/open/` (small, openly licensed).
- **fetch:** `python scripts/fetch_data.py --only <id>` downloads it to
  `data/raw/<id>/` (gitignored). Add `--audio` for speech audio.
- **manual:** download by hand from the link.

## Speech

| id | Hours | Utterances | License | Get it | Notes |
| --- | --- | --- | --- | --- | --- |
| `sukuma-speech-corpus` | 111.6 | 21,744 | CC BY 4.0 | fetch (19 MB text; audio size not listed, likely several GB) | Read speech, 283 participant records, speaker metadata (gender, age group, region, district, SNR). Largest by far. Published 2026-09 by [joseph-telemala](https://huggingface.co/datasets/joseph-telemala/sukuma-speech-corpus); prompt-text source not documented. Only 780 distinct sentences, and the official test split reuses all of its sentences from train; use `data/splits/sukuma-speech-corpus_disjoint.csv` to test on unseen sentences. |
| `sukuma-voices-acl` | 7.47 | 3,260 train / 362 test (+2 synthetic test sets) | Apache-2.0 (Hub card) | fetch `--audio` (233 MB) | Bible readings. Release behind [Mgonzo et al., LoResLM 2026](https://aclanthology.org/2026.loreslm-1.25/). Baseline: Whisper Large v3, 25.19% WER. |
| `sukuma-voices` | 19.56 | 6,871 | CC BY 4.0 | fetch `--audio` (8.1 GB) | Larger [Sukuma Voices](https://github.com/sartify/sukuma-voices) release, Bible narratives. |
| `global-recordings-suk` | n/a | n/a | GRN terms (not open) | manual | [Global Recordings Network](https://globalrecordings.net/en/language/suk) audio, untranscribed. |

## Text

| id | Size | License | Get it | Notes |
| --- | --- | --- | --- | --- |
| `africa-corpus-bible` | 46,989 sentences, ~8 MB | **Copyrighted** | fetch, then `scripts/download_afrispeech_text.py` | Three Sukuma Bibles (version ids 1512, 1517, 2684) from [AfriSpeech/africa-corpus](https://huggingface.co/datasets/AfriSpeech/africa-corpus). None is public domain. Local research use only. |
| `finepdfs-suk` | 6.5 MB | ODC-By 1.0 | fetch | [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) PDF text tagged Sukuma by language ID. Sentence-level audit: 70% of words Sukuma, the rest mostly neighboring Bantu languages (Nilamba Bible) and unclear text. See `reports/web_audit.md`. |
| `dcad2000-suk` | 1.3 MB | Other (see dataset) | fetch | [DCAD-2000](https://huggingface.co/datasets/openbmb/DCAD-2000) re-cleaning of FineWeb-2; overlaps `fineweb2-suk`. |
| `fineweb2-suk` | 0.6 MB | ODC-By 1.0 | fetch | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) web text tagged Sukuma. 94% Sukuma by sentence, but about 88% of that is Bible text. |
| `glotcc-suk` | 0.1 MB | CC0 1.0 | fetch | [GlotCC-V1](https://huggingface.co/datasets/cis-lmu/GlotCC-V1) minority-language web text. |
| `udhr-suk` | 1,361 words | Public domain | In repo | UDHR in Sukuma ([OHCHR](https://www.ohchr.org/en/human-rights/universal-declaration/translations/sukuma), UNDP Tanzania), plus Swahili and English. The only general-domain, non-religious text found. |
| `storybooks-tanzania-suk` | 4 stories, 31 sentences | CC BY 3.0 (2) / CC BY-NC 3.0 (2) | `scripts/build_extra_pairs.py` downloads them | Kisukuma children's stories from [Global Storybooks Tanzania](https://global-asp.github.io/storybooks-tanzania/stories/suk) (from the African Storybook), with Swahili and English for every page. Translated by Edgar & Nicholaus Ngelela. Used as extra training pairs; credit the authors. |
| `kisukuma-website` | 316 answers, 6 speakers (export of 2026-11-27) | Contributors' data; not public | manual: admin page export | Everyday Sukuma written by speakers on the project's own data-collection website, each paired with the Swahili prompt. `scripts/prepare_collected.py` checks it; half of the prompts go to training, half stay as the test. |
| `nukta-kamusi-suk` | 169 phrases (Sukuma, English), 94 words (Sukuma, Swahili, English) | No license stated | manual: PDF from [Nukta Kamusi](https://kamusi.nukta.co.tz/languages/kisukuma) | Community dictionary, v1.0-alpha, with known errors. Phrases given Swahili by hand and reviewed. Local research use only until Nukta gives permission. |
| `afrimmt-ea` | 6,394 Swahili→Sukuma pairs (reported) | CC BY (reported) | not yet available | [AfriMMT-EA](https://aclanthology.org/2026.findings-eacl.179), Findings of EACL 2026. The paper says the data is released, but the repository is not public; source given only as "published resources". |

## Lexicon, typology and phonology

| id | Size | License | Get it | Notes |
| --- | --- | --- | --- | --- |
| `panlex-suk` | unknown | CC0 1.0 | fetch | [PanLex](https://huggingface.co/datasets/gtak1/panlex-meanings) expressions and meanings. CC0, so it can move into `data/open/` after review. |
| `grollemund-bantu-sukuma` | 194 forms | **CC BY-NC 4.0** | In repo | 100-concept lists for Sukuma and Ntuzu varieties ([lexibank](https://github.com/lexibank/grollemundbantu)). |
| `asjp-sukuma` | 36 forms | CC BY 4.0 | In repo | [ASJP](https://asjp.clld.org/) basic vocabulary in ASJPcode. |
| `grambank-sukuma` | 195 features | CC BY 4.0 | In repo | [Grambank](https://grambank.clld.org/languages/suku1261) grammar features. |
| `phoible-sukuma` | 57 segments | CC BY 4.0 | In repo | [PHOIBLE](https://phoible.org/inventories/view/1568) inventory 1568 with tones. |
| `wals-sukuma` | 17 features | CC BY 4.0 | In repo | [WALS](https://wals.info/languoid/lect/wals_code_skm) features (SVO order, etc.). |

## Models (baselines, not data)

| Model | Task | Notes |
| --- | --- | --- |
| [sartifyllc/sukuma-voices-asr](https://huggingface.co/sartifyllc/sukuma-voices-asr) | ASR | Whisper Large v3 fine-tune, 25.19% WER on Sukuma Voices. |
| [sartifyllc/sukuma-voices-tts](https://huggingface.co/sartifyllc/sukuma-voices-tts) | TTS | Orpheus 3B fine-tune, MOS 3.9 (human 4.6). |
| [facebook/mms-tts-suk](https://huggingface.co/facebook/mms-tts-suk) | TTS | Meta MMS VITS voice, CC BY-NC 4.0. |
| [Omnilingual ASR](https://arxiv.org/html/2511.09690v1) | ASR | Supports Sukuma (`suk_Latn`). Meta's [per-language table](https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv) reports 20.2 training hours and 2.0% CER on its own test data. Our zero-shot CTC 300M results: 52.4% WER / 10.9% CER on Sukuma Voices, 91.7% / 26.6% on 400 Speech Corpus clips (`reports/benchmark_summary.md`). |
| [nsomazr/whisper-small-sukuma](https://huggingface.co/nsomazr/whisper-small-sukuma), [HMkumbo/whisper-small-sukuma](https://huggingface.co/HMkumbo/whisper-small-sukuma) | ASR | Community fine-tunes; data and scores undocumented. |

## Checked and not available

Mozilla Common Voice (v27.0 scripted, v5.0 spontaneous; Sept 2026), Google
WAXAL, the Omnilingual ASR Corpus (model supports Sukuma, corpus has no
`suk_Latn`), MADLAD-400, Glot500-c, SIL Bloom, the eBible corpus, the
Christodoulopoulos Bible corpus, the Tatoeba Challenge, AfriSpeech
`african-corpus-jw`, Lacuna Fund datasets and the Bantu Basic Vocabulary
Database have no Sukuma. Leipzig's CURL crawl has 47 Sukuma sentences but no
download. `lexFollio/sukuma` on Hugging Face is not Sukuma-language data.
