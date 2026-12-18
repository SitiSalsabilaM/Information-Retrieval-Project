"""
Stratified 70/15/15 split (Train=840, Dev=180, Locked Test=180) with SHA-256
manifest, plus blind human review templates for 2 annotators and LLM
disagreement adjudication queue.

Usage:
  1. Generate splits & blind review sheets:
     python split_and_prepare_review.py
  2. After Annotator 1 & 2 fill in the blind sheets, compute Human IAA (Kappa)
     and generate the conflict log for adjudication:
     python split_and_prepare_review.py --finalize-review
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MERGED_CSV = BASE_DIR / "data" / "annotations" / "merged_annotations.csv"
SPLITS_DIR = BASE_DIR / "data" / "splits"
REVIEW_DIR = BASE_DIR / "data" / "human_review"

RANDOM_SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        first_line = sample.splitlines()[0] if sample else ""
        if ";" in first_line and "," not in first_line:
            delimiter = ";"
        elif "\t" in first_line and "," not in first_line:
            delimiter = "\t"
        else:
            delimiter = ","
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def run_split_and_prepare() -> None:
    if not MERGED_CSV.exists():
        raise FileNotFoundError(f"Tidak ditemukan: {MERGED_CSV}")

    rows = load_csv(MERGED_CSV)
    if len(rows) != 1200:
        print(f"[WARN] Jumlah baris={len(rows)} (diharapkan 1200).")

    # Build stratification key: emotion + provisional sentiment (merge rare strata per emotion)
    raw_keys = [
        f"{r['emotion']}_{r['consensus_sentiment'] or 'DISAGREE'}" for r in rows
    ]
    key_counts = Counter(raw_keys)
    strat_keys = [
        k if key_counts[k] >= 10 else f"{r['emotion']}_OTHER"
        for k, r in zip(raw_keys, rows)
    ]
    other_counts = Counter(strat_keys)
    rare_emotions = {
        r["emotion"] for k, r in zip(strat_keys, rows) if other_counts[k] < 10
    }
    strat_keys = [
        r["emotion"] if r["emotion"] in rare_emotions else k
        for k, r in zip(strat_keys, rows)
    ]

    train_rows, temp_rows, _, temp_keys = train_test_split(
        rows, strat_keys, test_size=0.30, random_state=RANDOM_SEED, stratify=strat_keys
    )
    dev_rows, test_rows = train_test_split(
        temp_rows, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_keys
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    full_fields = list(rows[0].keys())
    train_path = SPLITS_DIR / "train.csv"
    dev_path = SPLITS_DIR / "dev.csv"
    test_path = SPLITS_DIR / "locked_test.csv"

    write_csv(train_path, train_rows, full_fields)
    write_csv(dev_path, dev_rows, full_fields)
    write_csv(test_path, test_rows, full_fields)

    # Verify zero ID overlap across splits
    train_ids = {r["id"] for r in train_rows}
    dev_ids = {r["id"] for r in dev_rows}
    test_ids = {r["id"] for r in test_rows}
    assert not (train_ids & dev_ids)
    assert not (train_ids & test_ids)
    assert not (dev_ids & test_ids)

    manifest = {
        "random_seed": RANDOM_SEED,
        "split_ratio": "70/15/15",
        "zero_overlap_verified": True,
        "splits": {
            "train": {
                "file": str(train_path.relative_to(BASE_DIR)),
                "count": len(train_rows),
                "sha256": sha256_file(train_path),
                "emotion_dist": dict(Counter(r["emotion"] for r in train_rows)),
                "ids": sorted(train_ids),
            },
            "dev": {
                "file": str(dev_path.relative_to(BASE_DIR)),
                "count": len(dev_rows),
                "sha256": sha256_file(dev_path),
                "emotion_dist": dict(Counter(r["emotion"] for r in dev_rows)),
                "ids": sorted(dev_ids),
            },
            "locked_test": {
                "file": str(test_path.relative_to(BASE_DIR)),
                "count": len(test_rows),
                "sha256": sha256_file(test_path),
                "emotion_dist": dict(Counter(r["emotion"] for r in test_rows)),
                "ids": sorted(test_ids),
            },
        },
    }
    manifest_path = SPLITS_DIR / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Blind human review sheets for Locked Test (180 rows)
    # NO LLM labels or emotion labels shown -> truly blind!
    blind_fields = [
        "id",
        "tweet",
        "human_sentiment",
        "human_emotion",
        "human_evidence_span",
        "human_policy_ref",
        "notes",
    ]
    blind_rows = [
        {
            "id": r["id"],
            "tweet": r["tweet"],
            "human_sentiment": "",
            "human_emotion": "",
            "human_evidence_span": "",
            "human_policy_ref": "",
            "notes": "",
        }
        for r in test_rows
    ]
    ann1_path = REVIEW_DIR / "annotator_1_blind_test.csv"
    ann2_path = REVIEW_DIR / "annotator_2_blind_test.csv"
    write_csv(ann1_path, blind_rows, blind_fields)
    write_csv(ann2_path, blind_rows, blind_fields)

    # Disagreement adjudication queue (Train/Dev rows where best 2 LLMs disagreed)
    split_lookup = {r["id"]: "train" for r in train_rows}
    split_lookup.update({r["id"]: "dev" for r in dev_rows})
    split_lookup.update({r["id"]: "locked_test" for r in test_rows})

    dis_rows = []
    for r in rows:
        if r.get("needs_human_adjudication") == "True" and split_lookup[r["id"]] != "locked_test":
            dis_rows.append({
                "split": split_lookup[r["id"]],
                "id": r["id"],
                "tweet": r["tweet"],
                "emotion": r["emotion"],
                "qwen_sentiment": r.get("qwen_sentiment", ""),
                "gemini_sentiment": r.get("gemini_sentiment", ""),
                "gpt-oss_sentiment": r.get("gpt-oss_sentiment", ""),
                "qwen_evidence": r.get("qwen_evidence", ""),
                "gemini_evidence": r.get("gemini_evidence", ""),
                "adjudicated_sentiment": "",
                "adjudicated_evidence_span": "",
                "resolution_notes": "",
            })
    dis_fields = list(dis_rows[0].keys()) if dis_rows else [
        "split", "id", "tweet", "emotion", "adjudicated_sentiment", "resolution_notes"
    ]
    dis_path = REVIEW_DIR / "train_dev_disagreement_adjudication.csv"
    write_csv(dis_path, dis_rows, dis_fields)

    print("=== STRATIFIED SPLIT & BLIND REVIEW SHEETS SELESAI ===")
    print(f"Train       : {len(train_rows)} baris -> {train_path}")
    print(f"Dev         : {len(dev_rows)} baris -> {dev_path}")
    print(f"Locked Test : {len(test_rows)} baris -> {test_path}")
    print(f"Manifest    : {manifest_path}")
    print(f"Blind Ann 1 : {ann1_path}")
    print(f"Blind Ann 2 : {ann2_path}")
    print(f"Adjudication: {len(dis_rows)} baris (train/dev disagree) -> {dis_path}")


def finalize_human_review() -> None:
    ann1_path = REVIEW_DIR / "annotator_1_blind_test.csv"
    ann2_path = REVIEW_DIR / "annotator_2_blind_test.csv"
    if not ann1_path.exists() or not ann2_path.exists():
        raise FileNotFoundError("File annotator_1_blind_test.csv / annotator_2_blind_test.csv belum ada.")

    r1 = {r["id"]: r for r in load_csv(ann1_path)}
    r2 = {r["id"]: r for r in load_csv(ann2_path)}
    common = [
        rid
        for rid in r1
        if rid in r2
        and r1[rid]["human_sentiment"].strip()
        and r2[rid]["human_sentiment"].strip()
    ]
    if len(common) < 2:
        raise ValueError(
            "Belum ada cukup baris yang diisi oleh kedua annotator manusia di annotator_1_blind_test.csv dan annotator_2_blind_test.csv."
        )

    y1 = [r1[i]["human_sentiment"].strip().capitalize() for i in common]
    y2 = [r2[i]["human_sentiment"].strip().capitalize() for i in common]
    agree_count = sum(1 for a, b in zip(y1, y2) if a == b)
    kappa = float(cohen_kappa_score(y1, y2))

    conflicts = []
    for i, a, b in zip(common, y1, y2):
        if a != b:
            conflicts.append({
                "id": i,
                "tweet": r1[i]["tweet"],
                "ann1_sentiment": a,
                "ann2_sentiment": b,
                "ann1_evidence": r1[i]["human_evidence_span"],
                "ann2_evidence": r2[i]["human_evidence_span"],
                "final_adjudicated_sentiment": "",
                "final_evidence_span": "",
                "resolution_notes": "",
            })

    conflict_path = REVIEW_DIR / "test_disagreement_log.csv"
    write_csv(
        conflict_path,
        conflicts,
        [
            "id",
            "tweet",
            "ann1_sentiment",
            "ann2_sentiment",
            "ann1_evidence",
            "ann2_evidence",
            "final_adjudicated_sentiment",
            "final_evidence_span",
            "resolution_notes",
        ],
    )

    report = {
        "n_reviewed": len(common),
        "raw_agreement_pct": round(agree_count / len(common) * 100.0, 2),
        "human_cohen_kappa": round(kappa, 4),
        "n_conflicts": len(conflicts),
        "conflict_log_file": str(conflict_path.relative_to(BASE_DIR)),
    }
    report_path = REVIEW_DIR / "human_iaa_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== HUMAN IAA REPORT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Stratified Split & Blind Human Review")
    parser.add_argument(
        "--finalize-review",
        action="store_true",
        help="Hitung Cohen's Kappa 2 annotator manusia dan buat log konflik adjudikasi.",
    )
    args = parser.parse_args()
    if args.finalize_review:
        finalize_human_review()
    else:
        run_split_and_prepare()


if __name__ == "__main__":
    main()
