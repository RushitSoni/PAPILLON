#!/usr/bin/env python3
"""Score the audited Hindi CSV with COMETKiwi WITHOUT re-translating anything.

How it works
  * Matches each row of the updated CSV to a row of the original run by the English text
    (user_query + target_response).
  * For each field (user_query, target_response, redacted_query):
      - Hindi unchanged vs. the old run  -> reuse the old COMETKiwi score (no GPU needed)
      - Hindi changed by the audit       -> re-score. The old chunk boundaries are carried over
                                            to the new Hindi with a character diff, so scoring stays
                                            chunk-based like the original run. If that fails, the whole
                                            field is scored as one pair (flagged, may be truncated at
                                            512 tokens by the model).
      - row not found in the old run     -> whole-field scoring (flagged).
  * Writes <outdir>/comet_updated_scores.csv and <outdir>/summary.txt. Old output is never touched.

Use --dry-run (no GPU, no comet import) to see the match / changed counts first.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import pandas as pd

COMET_NAME = "Unbabel/wmt22-cometkiwi-da"   # same model as pupa_hindi_pipeline.py
FIELDS = ["user_query", "target_response", "redacted_query"]


def norm(s) -> str:
    return str(s).replace("\r\n", "\n").strip()


def load_old_chunks(path: Path) -> dict:
    """(row_id, field) -> list of chunk dicts sorted by chunk_idx (last duplicate wins)."""
    tmp: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            tmp[(str(o["row_id"]), o["field"], int(o["chunk_idx"]))] = o
    out: dict = {}
    for (rid, fld, idx), o in sorted(tmp.items()):
        out.setdefault((rid, fld), []).append(o)
    return out


def realign(old_text: str, new_text: str, olds: list):
    """Carry the old chunk boundaries over to the edited Hindi text.
    Returns [(src, new_mt, old_mt), ...] or None if the old chunks can't be located."""
    old_text, new_text = norm(old_text), norm(new_text)
    spans, cursor = [], 0
    for o in olds:
        mt = norm(o["mt"])
        idx = old_text.find(mt, cursor)
        if idx < 0:
            return None
        spans.append((idx, idx + len(mt)))
        cursor = idx + len(mt)
    ops = difflib.SequenceMatcher(None, old_text, new_text, autojunk=False).get_opcodes()

    def m(p: int) -> int:
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= p <= i2:
                if tag == "equal":
                    return j1 + (p - i1)
                if p == i1:
                    return j1
                if p == i2:
                    return j2
                return j1 + round((p - i1) * (j2 - j1) / max(1, i2 - i1))
        return len(new_text)

    res = []
    for k, ((s, e), o) in enumerate(zip(spans, olds)):
        ns = 0 if k == 0 else m(s)
        ne = len(new_text) if k == len(spans) - 1 else m(e)
        piece = new_text[ns:ne].strip()
        if not piece:
            return None
        res.append((o["src"], piece, norm(o["mt"])))
    return res


def weighted(scores, srcs) -> float:
    w = [max(1, len(s)) for s in srcs]
    return sum(a * b for a, b in zip(scores, w)) / sum(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="updated CSV (converted from the audit xlsx)")
    ap.add_argument("--old-input", default="PUPA_TNB.csv", help="original English CSV of the old run")
    ap.add_argument("--old-output", default="output", help="folder of the old run")
    ap.add_argument("--outdir", default="comet_updated")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="only report matches / changes; no model")
    args = ap.parse_args()

    old_out = Path(args.old_output)
    new = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    old_en = pd.read_csv(args.old_input, dtype=str, keep_default_na=False)
    old_hi = pd.read_csv(old_out / "pupa_tnb_hindi.csv", dtype=str, keep_default_na=False)
    if len(old_en) != len(old_hi):
        sys.exit(f"Old English CSV ({len(old_en)} rows) and old Hindi output ({len(old_hi)} rows) differ in length")
    quality = pd.read_csv(old_out / "translation_quality.csv", dtype=str, keep_default_na=False)
    quality = quality[quality["status"] == "comet_scored"]
    old_score = {(r["row_id"], r["field"]): float(r["cometkiwi_weighted_mean"]) for _, r in quality.iterrows()}
    old_chunks = load_old_chunks(old_out / "comet_pairs.jsonl")

    # English text -> old row index (each old row used at most once)
    key_to_idx: dict = {}
    for i in range(len(old_en)):
        key_to_idx.setdefault((norm(old_en.at[i, "user_query"]), norm(old_en.at[i, "target_response"])), []).append(i)

    records, pending = [], []   # pending: dicts with "pairs" to score
    for ni in range(len(new)):
        key = (norm(new.at[ni, "user_query"]), norm(new.at[ni, "target_response"]))
        cands = key_to_idx.get(key)
        oi = cands.pop(0) if cands else None
        for fld in FIELDS:
            src, hi = norm(new.at[ni, fld]), norm(new.at[ni, fld + "_hi"])
            base = {"new_row_id": new.at[ni, "row_id"] if "row_id" in new.columns else str(ni),
                    "old_row_id": "" if oi is None else str(oi), "field": fld}
            if not src or not hi:
                records.append({**base, "status": "empty_field_skipped"})
                continue
            if oi is not None and norm(old_hi.at[oi, fld + "_hi"]) == hi:
                sc = old_score.get((str(oi), fld))
                records.append({**base, "status": "reused_old_score" if sc is not None else "unchanged_no_old_score",
                                "old_score": sc, "new_score": sc})
                continue
            # changed (or unmatched) -> needs scoring
            pairs, method = None, "whole_field"
            if oi is not None and (str(oi), fld) in old_chunks:
                pairs = realign(old_hi.at[oi, fld + "_hi"], hi, old_chunks[(str(oi), fld)])
                if pairs:
                    method = "chunk_realigned"
            if not pairs:
                pairs = [(src, hi, "")]
            status = "rescored" if oi is not None else "unmatched_rescored"
            pending.append({**base, "status": status, "method": method,
                            "old_score": old_score.get((str(oi), fld)) if oi is not None else None,
                            "pairs": pairs})

    n_reused = sum(r["status"] == "reused_old_score" for r in records)
    n_unmatched_rows = sum(1 for p in pending if p["status"] == "unmatched_rescored")
    n_chunk = sum(p["method"] == "chunk_realigned" for p in pending)
    n_whole = sum(p["method"] == "whole_field" for p in pending)
    n_pairs = sum(len(p["pairs"]) for p in pending)
    print(f"rows in updated CSV: {len(new)}  | fields reused (old score): {n_reused}")
    print(f"fields to re-score: {len(pending)}  (chunk-realigned: {n_chunk}, whole-field: {n_whole}, "
          f"of which unmatched-to-old-run: {n_unmatched_rows})  | pairs to score: {n_pairs}")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print("dry-run: no model loaded, nothing written")
        return

    if pending:
        from comet import download_model, load_from_checkpoint
        import torch
        print("Loading", COMET_NAME)
        model = load_from_checkpoint(download_model(COMET_NAME))
        flat = [{"src": s, "mt": t} for p in pending for (s, t, _) in p["pairs"]]
        pred = model.predict(flat, batch_size=args.batch_size, gpus=1 if torch.cuda.is_available() else 0,
                             progress_bar=False)
        scores = list(pred.scores if hasattr(pred, "scores") else pred[0])
        k = 0
        for p in pending:
            n = len(p["pairs"])
            sc = scores[k:k + n]
            k += n
            p["new_score"] = weighted(sc, [s for (s, _, _) in p["pairs"]])
            p["n_chunks"] = n
            records.append({kk: v for kk, v in p.items() if kk != "pairs"})

    df = pd.DataFrame(records)
    df["delta"] = pd.to_numeric(df.get("new_score"), errors="coerce") - pd.to_numeric(df.get("old_score"), errors="coerce")
    df.to_csv(out / "comet_updated_scores.csv", index=False, encoding="utf-8-sig")

    lines = [f"rows: {len(new)}", f"fields reused from old run: {n_reused}", f"fields re-scored: {len(pending)}"]
    for fld in FIELDS:
        d = df[(df["field"] == fld) & df["new_score"].notna()]
        if len(d):
            lines.append(f"{fld}: mean new COMETKiwi = {pd.to_numeric(d['new_score']).mean():.4f} (n={len(d)})")
    changed = df[df["status"].isin(["rescored", "unmatched_rescored"]) & df["delta"].notna()]
    if len(changed):
        lines.append(f"re-scored fields with an old score: mean delta = {changed['delta'].mean():+.4f} (n={len(changed)})")
    lines.append("Note: whole_field rows may be truncated at 512 tokens by the model; compare chunk_realigned/reused rows first.")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote", out / "comet_updated_scores.csv")


if __name__ == "__main__":
    main()
