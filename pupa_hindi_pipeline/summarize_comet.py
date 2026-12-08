"""Summarise COMETKiwi scores. Usage: python summarize_comet.py output/"""
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "output")
q = pd.read_csv(out / "translation_quality.csv", dtype=str, keep_default_na=False)
f = pd.read_csv(out / "translation_failures.csv", dtype=str, keep_default_na=False)

if (f.get("status", pd.Series(dtype=str)) == "comet_scoring_failed").any():
    print("COMET FAILED:\n", f[f.status == "comet_scoring_failed"].to_string()); sys.exit(1)

s = q[q.status == "comet_scored"].copy()
if s.empty:
    print("No comet_scored rows found - COMET did not run."); sys.exit(1)
s["score"] = s["cometkiwi_weighted_mean"].astype(float)

# mark fields excluded from clean stats: non-English source, or other validation flags
non_en = set(map(tuple, f[f.status == "non_english_source_flagged"][["row_id", "field"]].values))
review = set(map(tuple, f[f.status == "needs_review_flagged"][["row_id", "field"]].values))
s["non_english_source"] = [(r, c) in non_en for r, c in zip(s.row_id, s.field)]
s["needs_review"] = [(r, c) in review for r, c in zip(s.row_id, s.field)]

def desc(d):
    return d["score"].describe(percentiles=[.05, .25, .5, .75, .95]).round(4)

print("=== All scored fields ===");            print(s.groupby("field").apply(desc, include_groups=False).to_string())
clean = s[~s.non_english_source]
print("\n=== Excluding non-English sources ==="); print(clean.groupby("field").apply(desc, include_groups=False).to_string())
print("\nMean score, needs_review vs not (non-English excluded):")
print(clean.groupby(["field", "needs_review"])["score"].agg(["count", "mean"]).round(4).to_string())

s.to_csv(out / "comet_scores_annotated.csv", index=False, encoding="utf-8-sig")
low = s.sort_values("score").head(30)
low[["row_id", "conversation_hash", "field", "score", "non_english_source", "needs_review"]].to_csv(
    out / "comet_lowest30_for_manual_review.csv", index=False, encoding="utf-8-sig")
print(f"\nWrote comet_scores_annotated.csv and comet_lowest30_for_manual_review.csv in {out}")
