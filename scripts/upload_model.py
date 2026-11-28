"""Upload a trained translator to a PRIVATE Hugging Face repo, so `sukuma tr` works after a clone.

The model was trained on copyrighted Bible translations, so it must stay private:
this script creates the repo as private and refuses to upload to a public one.
After the upload, anyone logged in with an account that has access can run

    git clone https://github.com/hesronkija/sukuma-toolkit && cd sukuma-toolkit
    pip install -e ".[translate]"
    hf auth login            # once per machine
    sukuma tr "Nalija kaya"  # downloads the model the first time, then uses the cache

Run it where the model is, e.g. in Colab next to Drive (section 6 of
notebooks/colab_translation.ipynb):

    python scripts/upload_model.py /content/drive/MyDrive/sukuma-toolkit-models/nllb-suk-swh-v2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sukuma_toolkit.translate import DEFAULT_MODEL  # noqa: E402

# Training leftovers that the translator does not need.
SKIP = ["checkpoint-*", "*/checkpoint-*", "optimizer.pt", "scheduler.pt", "rng_state*.pth",
        "trainer_state.json", "training_args.bin", "runs/*"]

CARD = """---
license: other
license_name: research-only
language: [suk, sw]
base_model: facebook/nllb-200-distilled-600M
pipeline_tag: translation
---

# NLLB-600M fine-tuned for Sukuma -> Swahili (private, research use only)

Used by [sukuma-toolkit](https://github.com/hesronkija/sukuma-toolkit): `sukuma tr "Nalija kaya"`.
Trained on copyrighted Sukuma and Swahili Bible translations plus 425 everyday
pairs, so it must not be shared or made public. Results and limits are in the
toolkit's `reports/translation.md`.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path, help="folder from scripts/train_translator.py")
    ap.add_argument("--repo", default=DEFAULT_MODEL, help=f"Hugging Face repo id (default: {DEFAULT_MODEL})")
    args = ap.parse_args(argv)

    if not (args.model_dir / "config.json").exists():
        raise SystemExit(f"{args.model_dir} has no config.json: is this the trained model folder?")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(args.repo).private:
        raise SystemExit(f"{args.repo} is public. The Bible-trained model must stay private; "
                         "make the repo private on huggingface.co first.")
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=args.repo,
                    commit_message="Model card")
    api.upload_folder(folder_path=str(args.model_dir), repo_id=args.repo, ignore_patterns=SKIP,
                      commit_message=f"Upload {args.model_dir.name}")
    print(f"Uploaded {args.model_dir} to the private repo https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
