#!/usr/bin/env python3
"""English->Hindi translation pipeline for PUPA-TNB (v2).

Local IndicTrans2, no paid API. Changes vs v1:
  * Rows are keyed by `row_id` (positional), NOT conversation_hash: the CSV has duplicate hashes.
  * `pii_units` is translated too (-> `pii_units_hi`, '||'-separated, aligned with the original),
    with an audit map (`pii_unit_map.csv`) and a per-row coverage file (`pii_unit_coverage.csv`)
    for PAPILLON-style leak matching.
  * --pii-mode consistent (default): each row's PII units are masked in the English text and
    re-inserted as exactly the same Hindi string as in `pii_units_hi`, so string matching between
    `pii_units_hi` and the Hindi text is reliable.
  * Newlines/paragraph structure are preserved when chunks are re-joined.
  * Chunk budget is capped by the model's own max_source_positions (IndicTrans2 is trained on short
    sequences); output truncation (no EOS) is detected and flagged.
  * Resume restores quality records / failures / COMET pairs (persisted as JSONL).
  * Tighter literal protection ([REDACTED], URLs, emails) + leftover-placeholder detection.
Heavy imports (torch/transformers) are lazy so the helper logic can be tested offline.
"""
from __future__ import annotations
import argparse, csv, importlib.metadata, json, logging, re, sys
from pathlib import Path
from typing import Any

import pandas as pd

MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"
COMET_NAME = "Unbabel/wmt22-cometkiwi-da"
REQUIRED_COLUMNS = ["conversation_hash", "predicted_category", "user_query", "target_response", "pii_units", "redacted_query"]
TEXT_COLUMNS = ["user_query", "target_response", "redacted_query"]
PII_COL = "pii_units"
PII_SEP = "||"
MIN_PII_LEN = 2  # units shorter than this are translated/kept but never masked inside text

LITERAL_RE = re.compile(r"\[REDACTED\]|https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
OTHER_SCRIPT_RE = re.compile(r"[^\W\d_a-zA-Z\u0900-\u097F]")  # letters that are neither Latin nor Devanagari
KEY_FRAGMENT_RE = re.compile(r"ZXQPROTECTED", re.I)
RATIO_MIN, RATIO_MAX = 0.35, 3.0  # translated_chars / source_chars sanity band (only for len >= 100)


# ----------------------------------------------------------------------------- helpers
def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(outdir / "pipeline.log", encoding="utf-8")])


def is_already_hindi(text: str) -> bool:
    if not text or not text.strip():
        return True
    dev, lat = len(DEVANAGARI_RE.findall(text)), len(LATIN_RE.findall(text))
    return dev >= 12 and dev > lat


def mostly_other_script(text: str) -> bool:
    other = len(OTHER_SCRIPT_RE.findall(text))
    letters = other + len(LATIN_RE.findall(text)) + len(DEVANAGARI_RE.findall(text))
    return letters > 0 and other / letters > 0.3


def parse_units(cell: str) -> list[str]:
    """'a||b||c' -> ['a','b','c'] (original order, blanks dropped, duplicates kept for alignment)."""
    return [u.strip() for u in str(cell or "").split(PII_SEP) if u.strip()]


def jsonl_append(path: Path, objs: list[dict]) -> None:
    if objs:
        with path.open("a", encoding="utf-8") as f:
            for o in objs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")


def jsonl_load(path: Path, keyfn) -> dict:
    out: dict = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                out[keyfn(o)] = o  # later lines win -> a row redone after a crash never double counts
    return out


def protect(text: str, row_pii: dict[str, str]) -> tuple[str, dict[str, str], dict[str, str], int]:
    """Mask PII units (consistent mode) and literals with placeholders.

    Returns (masked, map_hi, map_src, n_pii). map_hi: key -> string to insert in the Hindi output
    (Hindi PII translation for PII units, original for literals). map_src: key -> original English.
    """
    map_hi: dict[str, str] = {}
    map_src: dict[str, str] = {}
    n_pii = 0

    def new_key(orig: str, hi: str) -> str:
        key = f"ZXQPROTECTED{len(map_hi):04d}QXZ"
        map_hi[key], map_src[key] = hi, orig
        return key

    if row_pii:
        alts = "|".join(re.escape(u) for u in sorted(row_pii, key=len, reverse=True))
        pat = re.compile(r"(?<!\w)(?:" + alts + r")(?!\w)", re.I)

        def pii_repl(m: re.Match[str]) -> str:
            nonlocal n_pii
            n_pii += 1
            return new_key(m.group(0), row_pii[m.group(0).lower()])

        text = pat.sub(pii_repl, text)
    text = LITERAL_RE.sub(lambda m: new_key(m.group(0), m.group(0)), text)
    return text, map_hi, map_src, n_pii


def restore(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    missing: list[str] = []
    for key, replacement in mapping.items():
        if key in text:
            text = text.replace(key, replacement)
        else:
            pat = re.compile(re.escape(key), re.I)
            if pat.search(text):
                text = pat.sub(lambda _: replacement, text)
            else:
                missing.append(replacement)
    return text, missing


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


class PreprocessedCounter:
    """Callable that looks like tokenizer(text) but counts the text exactly as the model will see it:
    after IndicProcessor preprocessing (Moses tokenisation, <IDn> placeholders for numbers/URLs/emails, language tags).
    Uses its OWN IndicProcessor instance: preprocess_batch pushes onto an internal queue that postprocess_batch pops,
    so sharing the translation processor would corrupt placeholder restoration."""

    def __init__(self, tokenizer, processor):
        self.tokenizer, self.processor = tokenizer, processor

    def __call__(self, text, add_special_tokens=True, truncation=False):
        pre = self.processor.preprocess_batch([text], src_lang="eng_Latn", tgt_lang="hin_Deva")[0]
        return self.tokenizer(pre, add_special_tokens=add_special_tokens, truncation=truncation)


def split_long(unit: str, tokenizer, max_tokens: int) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for word in unit.split():
        cand = word if not cur else cur + " " + word
        if token_count(tokenizer, cand) <= max_tokens:
            cur = cand
            continue
        if cur:
            pieces.append(cur)
            cur = ""
        if token_count(tokenizer, word) <= max_tokens:
            cur = word
            continue
        piece = ""  # a single enormous "word" (e.g. long URL-like blob): split by characters, never truncate
        for ch in word:
            if piece and token_count(tokenizer, piece + ch) > max_tokens:
                pieces.append(piece)
                piece = ch
            else:
                piece += ch
        cur = piece
    if cur:
        pieces.append(cur)
    return pieces


def split_paragraph(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Split one newline-free paragraph at sentence boundaries, then word boundaries."""
    if token_count(tokenizer, text) <= max_tokens:
        return [text]
    chunks: list[str] = []
    current = ""
    for sent in [s for s in re.split(r"(?<=[.!?।。！？])\s+", text) if s]:
        cand = sent if not current else current + " " + sent
        if token_count(tokenizer, cand) <= max_tokens:
            current = cand
            continue
        if current:
            chunks.append(current)
            current = ""
        if token_count(tokenizer, sent) <= max_tokens:
            current = sent
        else:
            pieces = split_long(sent, tokenizer, max_tokens)
            chunks.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        chunks.append(current)
    return chunks


def split_with_separators(text: str, tokenizer, max_tokens: int) -> list[tuple[str, str]]:
    """-> [(chunk, separator_that_followed_it)]. Line breaks/blank lines are kept as separators,
    so reassembly reproduces the original paragraph structure. Non-whitespace content is never dropped."""
    parts = re.split(r"(\n+)", str(text or ""))
    units: list[list[str]] = []
    for i in range(0, len(parts), 2):
        content = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if not content.strip():
            if units:
                units[-1][1] += content + sep
            continue
        subs = split_paragraph(content.strip(), tokenizer, max_tokens)
        for j, c in enumerate(subs):
            units.append([c, " " if j < len(subs) - 1 else sep])
    return [(c, s) for c, s in units]


def assemble(units: list[tuple[str, str]], translated: list[str]) -> str:
    return "".join(t + sep for t, (_, sep) in zip(translated, units)).strip()


def validate_translation(source: str, translated: str, missing: list[str], truncated: bool) -> list[str]:
    errors: list[str] = []
    if source.strip() and not translated.strip():
        errors.append("empty_translation")
    if missing:
        errors.append("protected_literal_missing")
    if KEY_FRAGMENT_RE.search(translated):
        errors.append("placeholder_leaked_into_output")
    if truncated:
        errors.append("possible_output_truncation")
    if source.strip() and translated.strip():
        dev, lat = len(DEVANAGARI_RE.findall(translated)), len(LATIN_RE.findall(translated))
        if len(translated) >= 80 and dev == 0 and lat > 20:
            errors.append("possibly_not_hindi")
        if len(source) >= 100:
            ratio = len(translated) / max(1, len(source))
            if ratio < RATIO_MIN or ratio > RATIO_MAX:
                errors.append("length_ratio_out_of_range")
    return errors


# ----------------------------------------------------------------------------- translator
class IndicTranslator:
    def __init__(self, device: str, max_input_tokens: int, batch_size: int, num_beams: int, max_new_tokens: int,
                 revision: str | None, use_cache: bool):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        try:
            from IndicTransToolkit import IndicProcessor
        except ImportError:  # newer package layouts
            from IndicTransToolkit.processor import IndicProcessor
        self.torch = torch
        self.device, self.batch_size, self.num_beams, self.use_cache = device, batch_size, num_beams, use_cache
        kw: dict[str, Any] = {"trust_remote_code": True}
        if revision:
            kw["revision"] = revision
        logging.info("Loading tokenizer/model: %s (revision=%s)", MODEL_NAME, revision)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **kw)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME, dtype=torch.float16 if device.startswith("cuda") else torch.float32, **kw)
        self.model.to(device).eval()
        self.processor = IndicProcessor(inference=True)
        self.tokenizer.model_max_length = 10**6  # we enforce our own limits; avoids misleading length warnings
        self.counter = PreprocessedCounter(self.tokenizer, IndicProcessor(inference=True))
        cfg = self.model.config
        self.hard_src = getattr(cfg, "max_source_positions", None)
        tgt = getattr(cfg, "max_target_positions", None)
        self.max_input_tokens = min(max_input_tokens, self.hard_src - 32) if self.hard_src else max_input_tokens
        self.max_new_tokens = min(max_new_tokens, tgt - 2) if tgt else max_new_tokens
        logging.info("Model limits: max_source_positions=%s max_target_positions=%s -> chunk budget=%d, max_new_tokens=%d",
                     self.hard_src, tgt, self.max_input_tokens, self.max_new_tokens)

    def translate_chunks(self, chunks: list[str]) -> tuple[list[str], list[bool]]:
        """Returns (translations, truncated_flags) in input order. Batches are length-sorted to cut padding."""
        torch = self.torch
        order = sorted(range(len(chunks)), key=lambda i: -len(chunks[i]))
        outs: list[str] = [""] * len(chunks)
        trunc: list[bool] = [False] * len(chunks)
        eos = self.tokenizer.eos_token_id
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                pre = self.processor.preprocess_batch([chunks[i] for i in idx], src_lang="eng_Latn", tgt_lang="hin_Deva")
                enc = self.tokenizer(pre, return_tensors="pt", padding=True, truncation=False)
                longest = int(enc["input_ids"].shape[1])
                if self.hard_src and longest > self.hard_src:
                    lens = enc["attention_mask"].sum(1).tolist()
                    bad = idx[int(max(range(len(lens)), key=lambda j: lens[j]))]
                    raise RuntimeError(f"Preprocessed input is {longest} tokens > model max_source_positions={self.hard_src}. "
                                       f"Lower --max-input-tokens. Offending chunk starts: {chunks[bad][:120]!r}")
                if longest > self.max_input_tokens + 16:
                    logging.warning("Batch of %d tokens exceeds chunk budget %d (tag overhead); proceeding (below hard limit).",
                                    longest, self.max_input_tokens)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                gen = self.model.generate(**enc, use_cache=self.use_cache, num_beams=self.num_beams,
                                          max_new_tokens=self.max_new_tokens, do_sample=False)
                dec = self.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                dec = self.processor.postprocess_batch(dec, lang="hin_Deva")
                for row_pos, i in enumerate(idx):
                    outs[i] = str(dec[row_pos]).strip()
                    if eos is not None:
                        trunc[i] = not bool((gen[row_pos] == eos).any().item())
        return outs, trunc


# ----------------------------------------------------------------------------- PII map
def build_pii_map(df: pd.DataFrame, translator: IndicTranslator, path: Path, resume: bool) -> dict[str, dict[str, str]]:
    """unit_en_lower -> {unit_en, unit_hi, status}. Persisted so resumed runs reuse identical strings."""
    first_form: dict[str, str] = {}
    for cell in df[PII_COL]:
        for u in parse_units(cell):
            first_form.setdefault(u.lower(), u)
    pmap: dict[str, dict[str, str]] = {}
    if resume and path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        pmap = {r["unit_en_lower"]: {"unit_en": r["unit_en"], "unit_hi": r["unit_hi"], "status": r["status"]} for _, r in old.iterrows()}
    todo: list[str] = []
    for k, u in first_form.items():
        if k in pmap:
            continue
        if LITERAL_RE.fullmatch(u) or not LATIN_RE.search(u):
            pmap[k] = {"unit_en": u, "unit_hi": u, "status": "kept_no_latin_letters_or_literal"}
        else:
            todo.append(k)
    if todo:
        logging.info("Translating %d unique PII units", len(todo))
        outs, trunc = translator.translate_chunks([first_form[k] for k in todo])
        for k, out, t in zip(todo, outs, trunc):
            u = first_form[k]
            if not out.strip():
                pmap[k] = {"unit_en": u, "unit_hi": u, "status": "empty_output_kept_english"}
            elif not DEVANAGARI_RE.search(out):
                pmap[k] = {"unit_en": u, "unit_hi": out, "status": "model_returned_latin"}
            else:
                pmap[k] = {"unit_en": u, "unit_hi": out, "status": "possible_truncation" if t else "ok"}
    rows = [{"unit_en_lower": k, **v} for k, v in pmap.items()]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return pmap


def write_pii_coverage(work: pd.DataFrame, df: pd.DataFrame, pmap: dict, source_cols: list[str], path: Path) -> None:
    """Per (row, unit): occurrences of the English unit in the source field and of the Hindi unit string in the
    translated field. Use *_en_count on redacted_query for your leak baseline, *_hi_count on redacted_query_hi after."""
    rows = []
    for i in range(len(df)):
        for u in parse_units(df.at[i, PII_COL]):
            hi = pmap[u.lower()]["unit_hi"]
            rec: dict[str, Any] = {"row_id": str(i), "conversation_hash": df.at[i, "conversation_hash"], "unit_en": u, "unit_hi": hi}
            pat = re.compile(r"(?<!\w)" + re.escape(u) + r"(?!\w)", re.I)
            for col in source_cols:
                rec[f"{col}_en_count"] = len(pat.findall(str(df.at[i, col])))
                rec[f"{col}_hi_count"] = str(work.at[i, col + "_hi"]).count(hi) if hi else 0
            rows.append(rec)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="pupa_hindi_output")
    ap.add_argument("--text-columns", default=",".join(TEXT_COLUMNS))
    ap.add_argument("--max-input-tokens", type=int, default=200, help="Chunk budget; auto-capped to model max_source_positions-32")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Auto-capped to model max_target_positions-2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-revision", default=None, help="Pin a Hugging Face commit hash for reproducibility")
    ap.add_argument("--no-cache", action="store_true", help="Pass use_cache=False to generate (workaround if remote code errors)")
    ap.add_argument("--pii-mode", choices=["consistent", "free"], default="consistent",
                    help="consistent: mask each row's PII units and insert the exact pii_units_hi string; free: let the model translate in context")
    ap.add_argument("--no-translate-pii", action="store_true", help="Leave pii_units untranslated (pii_units_hi = pii_units)")
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--comet-batch-size", type=int, default=16)
    ap.add_argument("--flag-below-score", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N rows (smoke test; use a separate --outdir)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    input_path, outdir = Path(args.input).expanduser().resolve(), Path(args.outdir).expanduser().resolve()
    setup_logging(outdir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input missing expected columns: {missing_cols}. Found: {list(df.columns)}")
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    n_dup = int(df["conversation_hash"].duplicated().sum())
    if n_dup:
        logging.warning("conversation_hash has %d duplicate values; rows are keyed by row_id (position) instead.", n_dup)
    source_cols = [c.strip() for c in args.text_columns.split(",") if c.strip()]
    bad = [c for c in source_cols if c not in df.columns]
    if bad:
        raise ValueError(f"Unknown text columns: {bad}")

    p = {k: outdir / v for k, v in dict(
        output="pupa_tnb_hindi.csv", checkpoint="checkpoint.csv", quality="translation_quality.csv",
        failures="translation_failures.csv", config="run_config.json", summary="run_summary.json",
        pii_map="pii_unit_map.csv", pii_cov="pii_unit_coverage.csv", rec_j="records.jsonl", fail_j="failures.jsonl",
        pair_j="comet_pairs.jsonl").items()}

    out_cols = [c + "_hi" for c in source_cols] + ["pii_units_hi"]
    resuming = args.resume and p["checkpoint"].exists()
    if resuming:
        work = pd.read_csv(p["checkpoint"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if (len(work) != len(df) or work["row_id"].tolist() != [str(i) for i in range(len(df))]
                or work["conversation_hash"].tolist() != df["conversation_hash"].tolist()):
            raise ValueError("Checkpoint rows do not match input (row_id/hash/order); refusing unsafe resume")
        logging.info("Resuming from %s", p["checkpoint"])
    else:
        work = df.copy()
        work.insert(0, "row_id", [str(i) for i in range(len(df))])
        for c in out_cols:
            work[c] = ""
        for k in ("rec_j", "fail_j", "pair_j"):
            p[k].unlink(missing_ok=True)

    config: dict[str, Any] = {"input": str(input_path), "rows": len(df), "duplicate_conversation_hashes": n_dup, "model": MODEL_NAME,
        "model_revision_requested": args.model_revision, "source_columns": source_cols, "pii_mode": args.pii_mode,
        "translate_pii": not args.no_translate_pii, "max_input_tokens_requested": args.max_input_tokens, "batch_size": args.batch_size,
        "num_beams": args.num_beams, "max_new_tokens_requested": args.max_new_tokens, "device": device, "comet_enabled": args.comet,
        "flag_below_score": args.flag_below_score, "limit": args.limit}
    translator = IndicTranslator(device, args.max_input_tokens, args.batch_size, args.num_beams, args.max_new_tokens,
                                 args.model_revision, not args.no_cache)
    versions = {}
    for pkg in ["torch", "transformers", "pandas", "sentencepiece", "accelerate", "IndicTransToolkit", "unbabel-comet"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    config["runtime"] = {"package_versions": versions, "effective_chunk_budget": translator.max_input_tokens,
        "effective_max_new_tokens": translator.max_new_tokens, "model_max_source_positions": translator.hard_src,
        "model_commit_hash": getattr(translator.model.config, "_commit_hash", None),
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None}
    p["config"].write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PII units -> Hindi (needed up front: consistent mode re-inserts exactly these strings)
    if args.no_translate_pii:
        pmap = {u.lower(): {"unit_en": u, "unit_hi": u, "status": "not_translated_by_flag"} for c in df[PII_COL] for u in parse_units(c)}
    else:
        pmap = build_pii_map(df, translator, p["pii_map"], resuming)
    work["pii_units_hi"] = [PII_SEP.join(pmap[u.lower()]["unit_hi"] for u in parse_units(c)) for c in df[PII_COL]]

    records = jsonl_load(p["rec_j"], lambda o: (o["row_id"], o["field"], o["status"]))
    failures = jsonl_load(p["fail_j"], lambda o: (o.get("row_id"), o.get("field"), o["status"]))
    pairs = jsonl_load(p["pair_j"], lambda o: (o["row_id"], o["field"], o["chunk_idx"]))

    for i in range(len(df)):
        row, row_id, chash = df.iloc[i], str(i), df.at[i, "conversation_hash"]
        row_pii = {}
        if args.pii_mode == "consistent":
            row_pii = {u.lower(): pmap[u.lower()]["unit_hi"] for u in parse_units(row[PII_COL]) if len(u) >= MIN_PII_LEN}
        pending: list[dict[str, Any]] = []
        new_rec: list[dict] = []
        new_fail: list[dict] = []
        new_pairs: list[dict] = []
        base = {"row_id": row_id, "conversation_hash": chash}
        for col in source_cols:
            out_col = col + "_hi"
            if resuming and str(work.at[i, out_col]).strip():
                continue
            source = str(row[col] or "")
            if not source.strip():
                work.at[i, out_col] = ""
                new_rec.append({**base, "field": col, "status": "empty_source", "chunks": 0, "retry_count": 0, "validation_errors": ""})
                continue
            if is_already_hindi(source):
                work.at[i, out_col] = source
                new_rec.append({**base, "field": col, "status": "already_hindi_kept", "chunks": 0, "retry_count": 0, "validation_errors": ""})
                continue
            if mostly_other_script(source):  # e.g. Arabic/Chinese source cells exist in this dataset; translated anyway, flagged
                new_fail.append({**base, "field": col, "status": "non_english_source_flagged", "source_text": source[:500]})
            masked, map_hi, map_src, n_pii = protect(source, row_pii)
            units = split_with_separators(masked, translator.counter, translator.max_input_tokens)
            pending.append({"column": col, "out_col": out_col, "source": source, "masked": masked, "map_hi": map_hi,
                            "map_src": map_src, "n_pii": n_pii, "units": units})
        if pending:
            all_chunks = [c for it in pending for c, _ in it["units"]]
            tr, tf = translator.translate_chunks(all_chunks)
            cur = 0
            for it in pending:
                n = len(it["units"])
                t_chunks, t_flags = tr[cur:cur + n], tf[cur:cur + n]
                cur += n
                text, missing = restore(assemble(it["units"], t_chunks), it["map_hi"])
                errors = validate_translation(it["source"], text, missing, any(t_flags))
                retries, final_units, final_chunks = 0, it["units"], t_chunks
                if errors:  # retry once with smaller chunks; keep whichever has fewer validation errors
                    retries = 1
                    r_units = split_with_separators(it["masked"], translator.counter, max(64, translator.max_input_tokens // 2))
                    r_tr, r_tf = translator.translate_chunks([c for c, _ in r_units])
                    r_text, r_missing = restore(assemble(r_units, r_tr), it["map_hi"])
                    r_errors = validate_translation(it["source"], r_text, r_missing, any(r_tf))
                    if len(r_errors) < len(errors):
                        text, errors, final_units, final_chunks = r_text, r_errors, r_units, r_tr
                work.at[i, it["out_col"]] = text
                rec = {**base, "field": it["column"], "status": "ok" if not errors else "needs_review_flagged", "chunks": len(final_units),
                       "retry_count": retries, "validation_errors": "|".join(errors), "source_chars": len(it["source"]),
                       "translation_chars": len(text), "protected_literals": len(it["map_hi"]), "pii_substitutions": it["n_pii"]}
                new_rec.append(rec)
                if errors:
                    new_fail.append({**rec, "source_text": it["source"], "translation_text": text})
                for k, ((c, _), t) in enumerate(zip(final_units, final_chunks)):
                    src_c, _ = restore(c, it["map_src"])
                    mt_c, _ = restore(t, it["map_hi"])
                    if src_c.strip() and mt_c.strip():
                        new_pairs.append({"row_id": row_id, "field": it["column"], "chunk_idx": k, "src": src_c, "mt": mt_c, "weight": max(1, len(src_c))})
        # persist: jsonl first, checkpoint last (a crash in between only causes a harmless, de-duplicated redo)
        jsonl_append(p["rec_j"], new_rec); jsonl_append(p["fail_j"], new_fail); jsonl_append(p["pair_j"], new_pairs)
        for o in new_rec: records[(o["row_id"], o["field"], o["status"])] = o
        for o in new_fail: failures[(o.get("row_id"), o.get("field"), o["status"])] = o
        for o in new_pairs: pairs[(o["row_id"], o["field"], o["chunk_idx"])] = o
        work.to_csv(p["checkpoint"], index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")
        if (i + 1) % 10 == 0 or i + 1 == len(df):
            logging.info("Processed %d/%d rows", i + 1, len(df))

    quality = list(records.values())
    fail_list = list(failures.values())
    if args.comet:
        try:
            from comet import download_model, load_from_checkpoint
            logging.info("Loading COMETKiwi %s", COMET_NAME)
            model = load_from_checkpoint(download_model(COMET_NAME))
            plist = sorted(pairs.values(), key=lambda o: (int(o["row_id"]), o["field"], o["chunk_idx"]))
            if plist:
                pred = model.predict([{"src": o["src"], "mt": o["mt"]} for o in plist], batch_size=args.comet_batch_size,
                                     gpus=1 if device.startswith("cuda") else 0)
                scores = getattr(pred, "scores", pred)
                grouped: dict[tuple[str, str], list[tuple[float, int]]] = {}
                for o, s in zip(plist, scores):
                    grouped.setdefault((o["row_id"], o["field"]), []).append((float(s), o["weight"]))
                for (rid, col), vals in grouped.items():
                    w = sum(s * wt for s, wt in vals) / sum(wt for _, wt in vals)
                    ch = work.at[int(rid), "conversation_hash"]
                    quality.append({"row_id": rid, "conversation_hash": ch, "field": col, "status": "comet_scored", "chunks": len(vals),
                                    "cometkiwi_weighted_mean": w, "note": "Source-length-weighted mean over aligned chunks; not a correctness probability."})
                    if args.flag_below_score is not None and w < args.flag_below_score:
                        fail_list.append({"row_id": rid, "conversation_hash": ch, "field": col, "status": "low_comet_score_flagged",
                                          "cometkiwi_weighted_mean": w, "threshold": args.flag_below_score})
            del model
        except Exception as exc:  # noqa: BLE001
            logging.exception("COMETKiwi scoring failed")
            fail_list.append({"status": "comet_scoring_failed", "error": repr(exc)})

    work.to_csv(p["output"], index=False, encoding="utf-8-sig")
    pd.DataFrame(quality).to_csv(p["quality"], index=False, encoding="utf-8-sig")
    pd.DataFrame(fail_list).to_csv(p["failures"], index=False, encoding="utf-8-sig")
    write_pii_coverage(work, df, pmap, source_cols, p["pii_cov"])
    summary = {"input_rows": len(df), "output_rows": len(work), "row_count_preserved": len(df) == len(work),
               "duplicate_conversation_hashes": n_dup, "row_ids_unique": work["row_id"].is_unique,
               "translated_columns": source_cols + ["pii_units"], "quality_records": len(quality), "flagged_records": len(fail_list),
               "unique_pii_units": len(pmap), "pii_status_counts": pd.Series([v["status"] for v in pmap.values()]).value_counts().to_dict(),
               "note": "Automatic checks and COMETKiwi do not replace human evaluation; report this limitation."}
    p["summary"].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Finished. rows=%d flagged=%d -> %s", len(work), len(fail_list), p["output"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
