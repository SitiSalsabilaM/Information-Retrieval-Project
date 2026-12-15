"""
Annotate dataset_1200.csv with sentiment using LLMs (gpt-oss, qwen, gemini)
guided by guideline_v1.0, with batching, compact prompt option, per-row JSONL
checkpointing, and automatic multi-token rotation. Computes pairwise Cohen's Kappa
and selects the best 2-LLM agreement pair.
"""

import argparse
import csv
import itertools
import json
import re
import time
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from token_manager import AllTokensExhaustedError, load_model_clients

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "processed" / "dataset_1200.csv"
GUIDELINE_PATH = BASE_DIR / "guideline_v1.md"
KEYS_PATH = BASE_DIR / "api_keys.json"
ANN_DIR = BASE_DIR / "data" / "annotations"

VALID_SENTIMENTS = {"Positive", "Negative", "Neutral", "Abstain"}

COMPACT_GUIDELINE = """Guideline Anotasi Sentimen Indonesia (guideline_v1.0):
- Pasal-1: Nilai maksud keseluruhan dalam konteks kalimat, bukan kata terpisah.
- Pasal-2.1 Positive: puas, memuji, dukungan, syukur, lega, antusias, senang (Joy/Love).
- Pasal-2.2 Negative: kecewa, keluhan, kritik, marah, sedih, takut, cemas (Anger/Sad/Fear).
- Pasal-2.3 Neutral: fakta/berita objektif tanpa opini, bersikap biasa saja, atau pertanyaan informatif murni.
- Pasal-2.4 Abstain: huruf acak/gibberish, terpotong tanpa konteks, atau sepenuhnya bahasa asing non-ID/EN.
- Pasal-3.1 Mixed: pilih sentimen yang paling dominan; jika benar-benar seimbang -> Neutral.
- Pasal-3.2 Sarkasme/Ironi: kata positif dengan konteks kejadian buruk/sindiran -> Negative.
- Pasal-3.3 Pertanyaan: tanya informatif -> Neutral; tanya retoris bernada kesal/frustrasi -> Negative.
- Pasal-3.4 Slang/Emoji: nilai sesuai makna gaul (mis. "keren parah" -> Positive); perhatikan partikel (sih, kok, dong) & emoji.
- Pasal-3.5 Kutipan: kutipan tanpa sikap penulis -> Neutral."""


def load_dataset(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_checkpoint(jsonl_path: Path) -> dict[str, dict]:
    done = {}
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("id") and rec.get("sentiment") in VALID_SENTIMENTS:
                    done[rec["id"]] = rec
            except json.JSONDecodeError:
                continue
    return done


def _loads_tolerant(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        sanitized = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        try:
            return json.loads(sanitized)
        except json.JSONDecodeError:
            # Fallback: decode multiple JSON objects/arrays (e.g. NDJSON or Extra data)
            decoder = json.JSONDecoder()
            items = []
            idx = 0
            n = len(sanitized)
            while idx < n:
                ch = sanitized[idx]
                if ch in "{[":
                    try:
                        val, end = decoder.raw_decode(sanitized, idx)
                        if isinstance(val, list):
                            items.extend(val)
                        elif isinstance(val, dict):
                            items.append(val)
                        idx = end
                        continue
                    except json.JSONDecodeError:
                        pass
                idx += 1
            if items:
                return items
            raise


def parse_batch_json(raw_text: str) -> list[dict]:
    """Extract and validate a JSON array (or object wrapping items) from LLM response."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        arr = re.search(r"\[.*\]", text, re.DOTALL)
        obj = re.search(r"\{.*\}", text, re.DOTALL)
        if arr:
            text = arr.group(0)
        elif obj:
            text = obj.group(0)

    parsed = _loads_tolerant(text)
    if isinstance(parsed, dict):
        # Handle {"items": [...]} or single object {...}
        for key in ("items", "results", "data", "annotations"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
        else:
            parsed = [parsed]

    results = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        raw_sent = str(item.get("sentiment", "")).strip().capitalize()
        if raw_sent not in VALID_SENTIMENTS:
            continue
        results.append({
            "id": str(item.get("id", "")).strip(),
            "sentiment": raw_sent,
            "confidence": float(item.get("confidence", 0.0)),
            "evidence_span": str(item.get("evidence_span", "")).strip(),
            "policy_ref": str(item.get("policy_ref", "")).strip(),
            "rationale": str(item.get("rationale", "")).strip(),
        })
    return results


def interpret_kappa(k: float) -> str:
    if k < 0.0:
        return "Poor"
    if k <= 0.20:
        return "Slight"
    if k <= 0.40:
        return "Fair"
    if k <= 0.60:
        return "Moderate"
    if k <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def build_system_prompt(use_full_guideline: bool) -> str:
    policy_text = (
        GUIDELINE_PATH.read_text(encoding="utf-8")
        if use_full_guideline
        else COMPACT_GUIDELINE
    )
    return (
        "Anda annotator linguistik teks opini Indonesia. Nilai setiap item secara independen "
        "berdasarkan guideline berikut. Jawab HANYA JSON array valid tanpa teks tambahan.\n\n"
        f"{policy_text}"
    )


def build_batch_prompt(batch: list[dict]) -> str:
    items_json = json.dumps(
        [{"id": r["id"], "tweet": r["tweet"]} for r in batch],
        ensure_ascii=False,
    )
    return (
        "Anotasi setiap item dalam array berikut sesuai guideline_v1.0.\n"
        f"Input: {items_json}\n\n"
        "Keluarkan JSON array ringkas dengan elemen persis:\n"
        '[{"id":"ID_XXXX","sentiment":"Positive|Negative|Neutral|Abstain",'
        '"confidence":0.0,"evidence_span":"kutipan persis","policy_ref":"Pasal-...",'
        '"rationale":"alasan maks 8 kata"}]'
    )


def annotate_model(
    alias: str,
    client,
    rows: list[dict],
    system_prompt: str,
    batch_size: int,
    delay: float,
) -> dict[str, dict]:
    jsonl_path = ANN_DIR / f"{alias}.jsonl"
    done = load_checkpoint(jsonl_path)
    remaining = [r for r in rows if r["id"] not in done]

    print(f"\n--- Model '{alias}' ({client.model}) ---")
    print(
        f"Sudah teranotasi: {len(done)}/{len(rows)} | "
        f"Tersisa: {len(remaining)} | Batch size: {batch_size}"
    )

    if not remaining:
        return done

    if not client.has_valid_tokens():
        print(f"[SKIP] '{alias}' belum memiliki token valid di api_keys.json.")
        return done

    row_map = {r["id"]: r for r in remaining}

    with open(jsonl_path, "a", encoding="utf-8") as fout:
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start : start + batch_size]
            user_prompt = build_batch_prompt(batch)
            try:
                raw_resp = client.generate(system_prompt, user_prompt)
                parsed_list = parse_batch_json(raw_resp)

                # Fallback positional match if single-item batch omitted id
                if len(batch) == 1 and len(parsed_list) == 1 and not parsed_list[0]["id"]:
                    parsed_list[0]["id"] = batch[0]["id"]

                saved_in_batch = 0
                for pred in parsed_list:
                    rid = pred["id"]
                    if rid not in row_map or rid in done:
                        continue
                    src = row_map[rid]
                    record = {
                        "id": rid,
                        "tweet": src["tweet"],
                        "emotion": src["emotion"],
                        "model_alias": alias,
                        "model_id": client.model,
                        "sentiment": pred["sentiment"],
                        "confidence": pred["confidence"],
                        "evidence_span": pred["evidence_span"],
                        "policy_ref": pred["policy_ref"],
                        "rationale": pred["rationale"],
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done[rid] = record
                    saved_in_batch += 1

                fout.flush()
                print(
                    f"[{alias}] Batch {start // batch_size + 1}: "
                    f"+{saved_in_batch}/{len(batch)} tersimpan (Total: {len(done)}/{len(rows)})"
                )

                if delay > 0:
                    time.sleep(delay)

            except AllTokensExhaustedError as e:
                print(f"\n[STOPPED] {e}")
                break
            except Exception as e:
                ids_str = f"{batch[0]['id']}..{batch[-1]['id']}"
                print(f"[{alias}] Error pada batch {ids_str}: {e}")
                continue

    return done


def evaluate_kappa_and_export(rows: list[dict], all_preds: dict[str, dict[str, dict]]) -> None:
    model_names = list(all_preds.keys())
    pair_results = []

    for m1, m2 in itertools.combinations(model_names, 2):
        common_ids = [
            r["id"]
            for r in rows
            if r["id"] in all_preds[m1] and r["id"] in all_preds[m2]
        ]
        if len(common_ids) < 2:
            continue

        y1 = [all_preds[m1][i]["sentiment"] for i in common_ids]
        y2 = [all_preds[m2][i]["sentiment"] for i in common_ids]
        agree = sum(1 for a, b in zip(y1, y2) if a == b)
        pct_agree = agree / len(common_ids) * 100.0
        kappa = float(cohen_kappa_score(y1, y2))

        pair_results.append({
            "model_1": m1,
            "model_2": m2,
            "n_overlap": len(common_ids),
            "raw_agreement_pct": round(pct_agree, 2),
            "cohen_kappa": round(kappa, 4),
            "interpretation": interpret_kappa(kappa),
        })

    pair_results.sort(key=lambda x: x["cohen_kappa"], reverse=True)

    print("\n================ HASIL PERBANDINGAN COHEN'S KAPPA ================")
    if not pair_results:
        print("Belum cukup pasangan model yang memiliki data overlap untuk dihitung.")
        return

    for pr in pair_results:
        print(
            f"{pr['model_1']:10s} vs {pr['model_2']:10s} | "
            f"N={pr['n_overlap']:4d} | Agree={pr['raw_agreement_pct']:6.2f}% | "
            f"Kappa={pr['cohen_kappa']:.4f} ({pr['interpretation']})"
        )

    best = pair_results[0]
    print("------------------------------------------------------------------")
    print(
        f"PASANGAN 2 LLM TERBAIK: {best['model_1']} + {best['model_2']} "
        f"(Cohen's Kappa = {best['cohen_kappa']:.4f} - {best['interpretation']})"
    )

    summary_path = ANN_DIR / "kappa_comparison.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"best_pair": best, "all_pairs": pair_results},
            f,
            indent=2,
            ensure_ascii=False,
        )

    merged_path = ANN_DIR / "merged_annotations.csv"
    m1_best, m2_best = best["model_1"], best["model_2"]
    fieldnames = ["id", "tweet", "emotion"]
    for m in model_names:
        fieldnames.extend([f"{m}_sentiment", f"{m}_evidence", f"{m}_policy"])
    fieldnames.extend(["best_pair_agree", "consensus_sentiment", "needs_human_adjudication"])

    with open(merged_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            rid = r["id"]
            out = {"id": rid, "tweet": r["tweet"], "emotion": r["emotion"]}
            for m in model_names:
                pred = all_preds[m].get(rid, {})
                out[f"{m}_sentiment"] = pred.get("sentiment", "")
                out[f"{m}_evidence"] = pred.get("evidence_span", "")
                out[f"{m}_policy"] = pred.get("policy_ref", "")

            s1 = all_preds[m1_best].get(rid, {}).get("sentiment", "")
            s2 = all_preds[m2_best].get(rid, {}).get("sentiment", "")
            agree = bool(s1 and s2 and s1 == s2)
            out["best_pair_agree"] = agree
            out["consensus_sentiment"] = s1 if agree else ""
            out["needs_human_adjudication"] = not agree
            writer.writerow(out)

    print(f"Ringkasan Kappa tersimpan : {summary_path}")
    print(f"Tabel gabungan tersimpan  : {merged_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-LLM Sentiment Annotation & Cohen's Kappa")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-oss", "qwen", "gemini"],
        help="Daftar alias model dari api_keys.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Jumlah tweet per 1 API call (default 10 untuk hemat ~90%% token).",
    )
    parser.add_argument(
        "--full-guideline",
        action="store_true",
        help="Kirim isi lengkap guideline_v1.md (lebih boros token dibanding mode ringkas).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Batasi jumlah baris (0 = semua 1200 baris).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Jeda antar request (detik).",
    )
    parser.add_argument(
        "--skip-annotate",
        action="store_true",
        help="Lewati panggilan API dan langsung hitung Cohen's Kappa dari hasil yang ada.",
    )
    args = parser.parse_args()

    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"{DATA_CSV} belum ada. Jalankan merge_and_sample.py terlebih dahulu."
        )

    ANN_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(DATA_CSV)
    if args.limit > 0:
        rows = rows[: args.limit]

    system_prompt = build_system_prompt(args.full_guideline)
    clients = load_model_clients(KEYS_PATH)

    all_preds: dict[str, dict[str, dict]] = {}
    for alias in args.models:
        if alias not in clients:
            print(f"[WARN] Model '{alias}' tidak ditemukan di api_keys.json, dilewati.")
            continue
        if args.skip_annotate:
            all_preds[alias] = load_checkpoint(ANN_DIR / f"{alias}.jsonl")
        else:
            all_preds[alias] = annotate_model(
                alias, clients[alias], rows, system_prompt, args.batch_size, args.delay
            )

    evaluate_kappa_and_export(rows, all_preds)


if __name__ == "__main__":
    main()
