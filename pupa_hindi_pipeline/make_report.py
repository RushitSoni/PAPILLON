#!/usr/bin/env python3
"""Build one self-contained report (HTML + optional Excel + row-level CSV) on how COMETKiwi
scores changed after the manual audit.

Inputs (all already on the cluster):
  --scores      comet_updated/comet_updated_scores.csv   (from score_updated_comet.py)
  --input       PUPA_TNB_updated.csv                     (audited Hindi, has REMARKS)
  --old-output  output/                                  (old run, for the "before" Hindi text)
Needs only pandas + numpy. Excel export is added automatically if openpyxl is installed.
"""
import argparse
import datetime as dt
import difflib
import html
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["user_query", "target_response", "redacted_query"]
PUNCT_MAP = str.maketrans({"ः": ":", "।": ".", "॥": ".", "’": "'", "‘": "'", "“": '"', "”": '"'})


def norm(s) -> str:
    return str(s).replace("\r\n", "\n").strip()


def skeleton(s: str) -> str:
    """Text with punctuation, symbols, spaces and format characters removed (letters/matras kept)."""
    s = unicodedata.normalize("NFC", s.translate(PUNCT_MAP))
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC")


def edit_info(old: str, new: str):
    """(edit_class, word_similarity, short text of what changed)"""
    w1, w2 = old.split(), new.split()
    sm = difflib.SequenceMatcher(None, w1, w2, autojunk=False)
    diffs = [(" ".join(w1[i1:i2]), " ".join(w2[j1:j2])) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    snippet = "; ".join(f"{a or '∅'} → {b or '∅'}" for a, b in diffs[:4]) + (f" (+{len(diffs) - 4} more)" if len(diffs) > 4 else "")
    if skeleton(old) == skeleton(new):
        cls = "punctuation / spacing only"
    elif sm.ratio() >= 0.95:
        cls = "minor wording edit"
    else:
        cls = "major rewrite"
    return cls, sm.ratio(), snippet


def sign_test_p(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return float("nan")
    m = max(pos, neg)
    tail = sum(math.comb(n, k) for k in range(m, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fmt(x, nd=4, sign=False):
    if pd.isna(x):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def table_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, escape=True, border=0, classes="t", na_rep="–")


def hist_svg(vals: np.ndarray, bins: int = 24, w: int = 760, h: int = 220) -> str:
    if len(vals) == 0:
        return ""
    lim = max(abs(vals.min()), abs(vals.max()), 1e-6)
    counts, edges = np.histogram(vals, bins=bins, range=(-lim, lim))
    top = counts.max() or 1
    pad_l, pad_b, pad_t = 36, 34, 10
    bw = (w - pad_l - 10) / bins
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Distribution of score changes" style="width:100%;max-width:{w}px">']
    zero_x = pad_l + (w - pad_l - 10) / 2
    for i, c in enumerate(counts):
        bh = (h - pad_b - pad_t) * c / top
        x = pad_l + i * bw
        mid = (edges[i] + edges[i + 1]) / 2
        col = "var(--up)" if mid > 0 else "var(--down)"
        parts.append(f'<rect x="{x:.1f}" y="{h - pad_b - bh:.1f}" width="{bw - 1.5:.1f}" height="{bh:.1f}" rx="2" fill="{col}"><title>{edges[i]:+.3f} to {edges[i+1]:+.3f}: {c} fields</title></rect>')
    parts.append(f'<line x1="{zero_x:.1f}" x2="{zero_x:.1f}" y1="{pad_t}" y2="{h - pad_b}" stroke="var(--muted)" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{zero_x:.1f}" y="{h - 14}" text-anchor="middle" fill="var(--muted)" font-size="12">0</text>')
    parts.append(f'<text x="{pad_l}" y="{h - 14}" fill="var(--muted)" font-size="12">{-lim:+.2f}</text>')
    parts.append(f'<text x="{w - 10}" y="{h - 14}" text-anchor="end" fill="var(--muted)" font-size="12">{lim:+.2f}</text>')
    parts.append(f'<text x="4" y="{pad_t + 10}" fill="var(--muted)" font-size="12">{top}</text>')
    parts.append("</svg>")
    return "".join(parts)


CSS = """
:root{--bg:#fff;--fg:#1c2330;--muted:#667085;--card:#f6f7f9;--line:#e3e6eb;--up:#2e8b57;--down:#c0503a;--accent:#2b5fd9}
@media (prefers-color-scheme:dark){:root{--bg:#14181f;--fg:#e8ebf0;--muted:#98a2b3;--card:#1d232c;--line:#2d3541;--up:#4cc38a;--down:#e87d65;--accent:#7aa2ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,Noto Sans,Noto Sans Devanagari,sans-serif}
main{max-width:1020px;margin:0 auto;padding:28px 18px 60px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
.sub{color:var(--muted);margin:0 0 20px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.card .k{color:var(--muted);font-size:13px}.card .v{font-size:26px;font-weight:650;margin-top:2px}
.up{color:var(--up)}.down{color:var(--down)}.note{background:var(--card);border-left:4px solid var(--accent);padding:10px 14px;border-radius:6px;margin:12px 0}
table.t{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}table.t th,table.t td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
table.t th{color:var(--muted);font-weight:600}.wrap{overflow-x:auto}ul{padding-left:20px}li{margin:4px 0}code{background:var(--card);padding:1px 5px;border-radius:4px}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="comet_updated/comet_updated_scores.csv")
    ap.add_argument("--input", default="PUPA_TNB_updated.csv")
    ap.add_argument("--old-output", default="output")
    ap.add_argument("--outdir", default="comet_updated")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    sc = pd.read_csv(args.scores, dtype={"new_row_id": str, "old_row_id": str})
    sc = sc[sc["old_score"].notna() & sc["new_score"].notna()].copy()
    sc["delta"] = sc["new_score"] - sc["old_score"]
    new = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    new.index = new["row_id"].astype(str) if "row_id" in new.columns else (new.index + 1).astype(str)
    old = pd.read_csv(Path(args.old_output) / "pupa_tnb_hindi.csv", dtype=str, keep_default_na=False)

    # ---- attach before/after Hindi, edit class, remarks ----
    cls, sim, snip, remarks = [], [], [], []
    for _, r in sc.iterrows():
        a = norm(old.at[int(r["old_row_id"]), r["field"] + "_hi"])
        b = norm(new.at[r["new_row_id"], r["field"] + "_hi"])
        if abs(r["delta"]) < 1e-12 and a == b:
            cls.append("unchanged"); sim.append(1.0); snip.append("")
        else:
            c, s, t = edit_info(a, b)
            cls.append(c); sim.append(s); snip.append(t)
        remarks.append(norm(new.at[r["new_row_id"], "REMARKS"]) if "REMARKS" in new.columns else "")
    sc["edit_class"], sc["word_similarity"], sc["what_changed"], sc["remarks"] = cls, sim, snip, remarks
    edited = sc[sc["edit_class"] != "unchanged"].copy()

    # ---- headline numbers ----
    n_fields, n_rows = len(sc), sc["new_row_id"].nunique()
    before, after = sc["old_score"].mean(), sc["new_score"].mean()
    up, down = int((edited["delta"] > 0).sum()), int((edited["delta"] < 0).sum())
    flat = len(edited) - up - down
    p_sign = sign_test_p(up, down)
    rowlvl = sc.groupby("new_row_id").agg(old_score=("old_score", "mean"), new_score=("new_score", "mean"),
                                          fields_edited=("edit_class", lambda s: int((s != "unchanged").sum())))
    rowlvl["delta"] = rowlvl["new_score"] - rowlvl["old_score"]
    rng = np.random.default_rng(0)
    d = rowlvl["delta"].to_numpy()
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    edited_mean = edited["delta"].mean() if len(edited) else float("nan")

    # ---- breakdown tables ----
    by_field = sc.groupby("field").agg(fields=("delta", "size"), before=("old_score", "mean"), after=("new_score", "mean"),
                                       edited=("edit_class", lambda s: int((s != "unchanged").sum()))).reset_index()
    by_field["change"] = by_field["after"] - by_field["before"]
    by_field = by_field.set_index("field").loc[[f for f in FIELDS if f in set(by_field["field"])]].reset_index()

    def grp(df, key):
        g = df.groupby(key).agg(edited_fields=("delta", "size"), improved=("delta", lambda s: int((s > 0).sum())),
                                worse=("delta", lambda s: int((s < 0).sum())), mean_change=("delta", "mean"),
                                median_change=("delta", "median")).reset_index()
        g["% improved"] = (100 * g["improved"] / g["edited_fields"]).round(1)
        return g

    by_class = grp(edited, "edit_class")
    order = {"punctuation / spacing only": 0, "minor wording edit": 1, "major rewrite": 2}
    by_class = by_class.sort_values("edit_class", key=lambda s: s.map(order)).reset_index(drop=True)
    edited["row has audit remarks"] = np.where(edited["remarks"] != "", "yes", "no")
    by_remark = grp(edited, "row has audit remarks")

    # ---- top lists ----
    def top(df, asc):
        t = df.sort_values("delta", ascending=asc).head(args.top)
        t = t[["new_row_id", "field", "old_score", "new_score", "delta", "edit_class", "what_changed", "remarks"]].copy()
        t["remarks"] = t["remarks"].str.slice(0, 160)
        t["what_changed"] = t["what_changed"].str.slice(0, 300)
        for c in ("old_score", "new_score"):
            t[c] = t[c].round(4)
        t["delta"] = t["delta"].round(4)
        return t.rename(columns={"new_row_id": "row", "remarks": "audit remarks"})
    gains, drops = top(edited, False), top(edited[edited["delta"] < 0], True)

    def rounded(df, cols, nd=4):
        df = df.copy()
        for c in cols:
            df[c] = df[c].round(nd)
        return df
    by_field_r = rounded(by_field, ["before", "after", "change"])
    by_class_r = rounded(by_class, ["mean_change", "median_change"])
    by_remark_r = rounded(by_remark, ["mean_change", "median_change"])

    # ---- auto-written findings ----
    cls_text = ""
    if len(by_class):
        best = by_class.sort_values("mean_change", ascending=False).iloc[0]
        cls_text = (f"<li>Largest average gain came from <b>{html.escape(best['edit_class'])}</b> "
                    f"(mean {best['mean_change']:+.4f} over {int(best['edited_fields'])} fields).</li>")
    sig = "unlikely to be chance" if (not math.isnan(p_sign) and p_sign < 0.01) else "not clearly different from chance"
    findings = (
        f"<ul><li>Mean COMETKiwi moved from <b>{before:.4f}</b> to <b>{after:.4f}</b> "
        f"(<span class=\"{'up' if after>=before else 'down'}\">{after-before:+.4f}</span>) across {n_rows} rows × {len(FIELDS)} fields.</li>"
        f"<li>The 95% bootstrap interval for the average per-row change is [{ci_lo:+.4f}, {ci_hi:+.4f}] "
        f"({'excludes' if ci_lo > 0 or ci_hi < 0 else 'includes'} zero).</li>"
        f"<li>Of {len(edited)} fields the audit changed, {up} improved ({100*up/max(1,len(edited)):.0f}%) and {down} got worse; "
        f"the improved/worse split is {sig} (two-sided sign test p = {p_sign:.2g}).</li>"
        f"<li>Mean change on edited fields only: {edited_mean:+.4f}.</li>{cls_text}</ul>")

    html_doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>COMET Audit Report</title><style>{CSS}</style></head><body><main>
<h1>Hindi translation: COMETKiwi before vs after manual audit</h1>
<p class="sub">Generated {dt.datetime.now():%Y-%m-%d %H:%M} · model Unbabel/wmt22-cometkiwi-da · {n_rows} rows, {n_fields} scored fields</p>
<div class="cards">
<div class="card"><div class="k">Mean score before</div><div class="v">{before:.4f}</div></div>
<div class="card"><div class="k">Mean score after</div><div class="v">{after:.4f}</div></div>
<div class="card"><div class="k">Change (all fields)</div><div class="v {'up' if after>=before else 'down'}">{after-before:+.4f}</div></div>
<div class="card"><div class="k">Edited fields improved</div><div class="v">{up} / {len(edited)}</div></div></div>
<h2>Key findings</h2>{findings}
<h2>By field</h2><div class="wrap">{table_html(by_field_r)}</div>
<h2>Distribution of score changes (edited fields)</h2>{hist_svg(edited['delta'].to_numpy())}
<p class="sub">Green = improved, red = worse. Fields the audit did not touch are excluded (their change is exactly 0).</p>
<h2>By type of edit</h2><div class="wrap">{table_html(by_class_r)}</div>
<p class="sub">Punctuation / spacing only = identical once punctuation, symbols and spaces are removed (e.g. visarga ः → :). Minor wording edit = word-level similarity ≥ 0.95. Major rewrite = below 0.95.</p>
<h2>Rows with audit remarks vs without</h2><div class="wrap">{table_html(by_remark_r)}</div>
<h2>Top {len(gains)} improvements</h2><div class="wrap">{table_html(gains)}</div>
<h2>Top {len(drops)} drops</h2><div class="wrap">{table_html(drops)}</div>
<h2>Method and limitations</h2><ul>
<li>"Before" is the machine translation from the original pipeline run; "after" is the audited Hindi (automatic punctuation fixes plus manual corrections). Both were scored with the same reference-free COMETKiwi model.</li>
<li>Fields whose Hindi did not change keep their original score. Edited fields were re-scored chunk by chunk using the original chunk boundaries and combined with a source-length-weighted mean, reconstructed from the pipeline's log note, so tiny systematic differences from the original aggregation are possible.</li>
<li>COMETKiwi estimates quality without a reference translation. It can penalise correct edits (restored placeholders, English codes, proper names) and does not replace human evaluation.</li>
<li>The audit's own summary states that the exhaustive manual semantic review of all 200 rows was not complete.</li></ul>
</main></body></html>"""
    (out / "pupa_comet_report.html").write_text(html_doc, encoding="utf-8")
    rowlvl.reset_index().round(4).to_csv(out / "rowlevel_scores.csv", index=False, encoding="utf-8-sig")
    print("wrote", out / "pupa_comet_report.html")
    print("wrote", out / "rowlevel_scores.csv")

    try:
        with pd.ExcelWriter(out / "pupa_comet_report.xlsx") as xw:
            pd.DataFrame({"metric": ["rows", "scored fields", "mean before", "mean after", "change", "bootstrap 95% CI low",
                                     "bootstrap 95% CI high", "edited fields", "improved", "worse", "sign-test p"],
                          "value": [n_rows, n_fields, before, after, after - before, ci_lo, ci_hi, len(edited), up, down, p_sign]}
                         ).to_excel(xw, sheet_name="Summary", index=False)
            by_field_r.to_excel(xw, sheet_name="By field", index=False)
            by_class_r.to_excel(xw, sheet_name="By edit type", index=False)
            by_remark_r.to_excel(xw, sheet_name="By remarks", index=False)
            gains.to_excel(xw, sheet_name="Top gains", index=False)
            drops.to_excel(xw, sheet_name="Top drops", index=False)
            rowlvl.reset_index().round(4).to_excel(xw, sheet_name="Per row", index=False)
            sc.drop(columns=["status", "method"], errors="ignore").to_excel(xw, sheet_name="All fields", index=False)
        print("wrote", out / "pupa_comet_report.xlsx")
    except ImportError:
        print("openpyxl not installed: skipped the Excel copy (HTML and CSV are complete)")


if __name__ == "__main__":
    main()
