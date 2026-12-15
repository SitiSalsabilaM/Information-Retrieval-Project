"""
Merge, clean, deduplicate, and stratified-sample 1,200 rows (200 per emotion)
from the 6 raw emotion CSV/TSV files in ./dataset/.
Generates SHA-256 manifests for research-grade reproducibility.
"""

import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "dataset"
OUT_DIR = BASE_DIR / "data" / "processed"

SAMPLES_PER_EMOTION = 200
RANDOM_SEED = 42

EXPECTED_FILES = {
    "AngerData.csv": "Anger",
    "FearData.csv": "Fear",
    "JoyData.csv": "Joy",
    "LoveData.csv": "Love",
    "NeutralData.csv": "Neutral",
    "SadData.csv": "Sad",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(text: str) -> str:
    """Light cleaning: normalize whitespace & mask @mentions for PII safety."""
    text = text.strip()
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_for_dedup(text: str) -> str:
    """Aggressive normalization only for detecting exact/near-duplicate texts."""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", "<url>", t)
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_raw_file(path: Path, default_emotion: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        delimiter = "\t" if "\t" in sample.splitlines()[0] else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        for r in reader:
            tweet = (r.get("Tweet") or r.get("tweet") or "").strip()
            label = (r.get("Label") or r.get("label") or default_emotion).strip()
            if tweet:
                rows.append({"raw_tweet": tweet, "emotion": label or default_emotion})
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    source_manifest = {
        "source_repo": "https://github.com/Ricco48/Emotion-Dataset-from-Indonesian-Public-Opinion",
        "random_seed": RANDOM_SEED,
        "samples_per_emotion": SAMPLES_PER_EMOTION,
        "raw_files": {},
    }

    seen_norm = set()
    by_emotion = {}

    for filename, emotion_name in EXPECTED_FILES.items():
        fpath = RAW_DIR / filename
        if not fpath.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {fpath}")

        raw_rows = load_raw_file(fpath, emotion_name)
        cleaned_rows = []
        dup_count = 0

        for item in raw_rows:
            cleaned = clean_text(item["raw_tweet"])
            norm = normalize_for_dedup(cleaned)
            if not norm or norm in seen_norm:
                dup_count += 1
                continue
            seen_norm.add(norm)
            cleaned_rows.append({
                "tweet": cleaned,
                "emotion": item["emotion"],
                "source_file": filename,
            })

        source_manifest["raw_files"][filename] = {
            "sha256": sha256_file(fpath),
            "raw_count": len(raw_rows),
            "unique_clean_count": len(cleaned_rows),
            "duplicates_or_empty_removed": dup_count,
        }
        by_emotion[emotion_name] = cleaned_rows

    sampled_all = []
    for emotion_name, pool in by_emotion.items():
        if len(pool) < SAMPLES_PER_EMOTION:
            raise ValueError(
                f"Data unik untuk {emotion_name} hanya {len(pool)}, kurang dari {SAMPLES_PER_EMOTION}!"
            )
        chosen = rng.sample(pool, SAMPLES_PER_EMOTION)
        sampled_all.extend(chosen)

    # Shuffle combined 1,200 rows deterministically
    rng.shuffle(sampled_all)

    out_csv = OUT_DIR / "dataset_1200.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "tweet", "emotion", "source_file"]
        )
        writer.writeheader()
        for idx, row in enumerate(sampled_all, start=1):
            writer.writerow({
                "id": f"ID_{idx:04d}",
                "tweet": row["tweet"],
                "emotion": row["emotion"],
                "source_file": row["source_file"],
            })

    emotion_dist = dict(Counter(r["emotion"] for r in sampled_all))
    output_manifest = {
        "output_file": str(out_csv.relative_to(BASE_DIR)),
        "sha256": sha256_file(out_csv),
        "total_rows": len(sampled_all),
        "emotion_distribution": emotion_dist,
        "source_details": source_manifest,
    }

    manifest_path = OUT_DIR / "dataset_1200_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(output_manifest, f, indent=2, ensure_ascii=False)

    print("=== MERGE & STRATIFIED SAMPLING SELESAI ===")
    print(f"Total baris tersimpan : {len(sampled_all)}")
    print(f"Distribusi emosi      : {emotion_dist}")
    print(f"File output           : {out_csv}")
    print(f"Manifest SHA-256      : {manifest_path}")


if __name__ == "__main__":
    main()
