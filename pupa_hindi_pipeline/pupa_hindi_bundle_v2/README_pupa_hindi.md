# PUPA-TNB English→Hindi pipeline (v2)

Local IndicTrans2 (`ai4bharat/indictrans2-en-indic-1B`). Adds `user_query_hi`, `target_response_hi`, `redacted_query_hi`
and **`pii_units_hi`**. All 237 rows are kept. `conversation_hash` and `predicted_category` are copied unchanged.

## What changed from v1
| Issue found | Fix |
|---|---|
| `conversation_hash` has 40 duplicates (197 unique / 237 rows) → v1 aborted at startup | Rows are keyed by a positional `row_id` (new first column). Hashes are never used as keys; duplicates only log a warning. |
| `pii_units` not translated | Translated per unit → `pii_units_hi` (same `||` format and order). Audit map: `pii_unit_map.csv`. |
| Hindi PII strings wouldn't reliably match Hindi text | `--pii-mode consistent` (default): each row's PII units are masked in the English text and re-inserted as *exactly* the `pii_units_hi` string. `--pii-mode free` lets the model translate in context (matching then becomes unreliable). |
| Resume dropped earlier quality records / COMET scores | Records, failures and COMET pairs are persisted to JSONL and reloaded on `--resume` (de-duplicated). |
| Newlines lost when chunks were re-joined | Line breaks/blank lines are kept as separators and restored. |
| 700-token chunks + 1024 new tokens | Defaults now 200 / 256, and **auto-capped from the model config** (`max_source_positions`, `max_target_positions`). Outputs with no EOS are flagged `possible_output_truncation`. IndicTrans2 is trained on short sequences (its model card examples use max_length 256); I could not download the model here to confirm the config values, so check `run_config.json → runtime` after the first run. |
| COMET pairs came from the first pass even if the retry was kept | Pairs now come from the output actually kept. |
| Over-broad placeholder regex | Only `[REDACTED]`, URLs, emails (+ PII units). Leftover placeholder text in output is flagged. |
| Extra checks | length-ratio sanity band; non-English-script source cells flagged (23 cells here contain mostly Arabic/CJK text and are translated "as English" → review them). |
| Misc | `--limit N` smoke test, `--model-revision`, `--no-cache`, UTF-8 BOM-safe checkpoint reads, filename fixed to `PUPA_TNB.csv`. |

## Environment (Tyrone cluster, from the user manual)
- Partition `rtx6000-fullgpu`, `--gres=gpu:rtx_pro:1` (RTX PRO 6000 Blackwell, 96 GB). Modules: `anaconda3-2025-12-2`, `cuda-13.0`.
- Blackwell GPUs need a recent PyTorch build (CUDA 12.8+ wheels). Install it first; don't let `pip install -r` downgrade it.
- Compute nodes may have no internet. **Pre-download on the master node** (same `HF_HOME` as in the Slurm file):
  ```bash
  export HF_HOME=$HOME/pupa_hindi_pipeline/hf_cache
  python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM as M; n='ai4bharat/indictrans2-en-indic-1B'; AutoTokenizer.from_pretrained(n, trust_remote_code=True); M.from_pretrained(n, trust_remote_code=True)"
  ```
  COMETKiwi (`--comet`) is gated: accept the license on Hugging Face and `huggingface-cli login`, then download it the same way.
- `trust_remote_code=True` is required; pin `--model-revision <commit>` once a run looks good and record it in the paper.

## Run
```bash
python selftest_offline.py PUPA_TNB.csv                       # logic checks, no GPU needed
python pupa_hindi_pipeline.py --input PUPA_TNB.csv --outdir smoke --limit 5   # smoke test first
sbatch pupa_hindi.slurm                                       # full run
python pupa_hindi_pipeline.py --input PUPA_TNB.csv --outdir output --resume   # after an interruption
```
If generation errors out with the remote code, retry with `--no-cache`.

## Outputs (`output/`)
- `pupa_tnb_hindi.csv` – `row_id` + original columns + `user_query_hi`, `target_response_hi`, `redacted_query_hi`, `pii_units_hi`.
- `pii_unit_map.csv` – `unit_en → unit_hi` with status (`ok`, `model_returned_latin`, `kept_no_latin_letters_or_literal`, …).
- `pii_unit_coverage.csv` – per row & unit: occurrences of the English unit in each source field (`*_en_count`) and of the Hindi unit string in each translated field (`*_hi_count`). For the PAPILLON-style leak measure, compare `redacted_query_en_count` (baseline leakage) with `redacted_query_hi_count`.
- `translation_quality.csv`, `translation_failures.csv`, `run_config.json`, `run_summary.json`, `pipeline.log`, plus `checkpoint.csv` and `*.jsonl` recovery files.

## PII notes / limitations
- Units are translated in isolation (lower-case names such as `rachel` may be transliterated imperfectly). Because consistent mode reuses that one string everywhere, matching stays exact even if the transliteration is not what a human would choose. For better names, replace the PII step with a transliteration model (e.g. IndicXlit) and keep the same map file format.
- Units with no Latin letters (numbers, `#29`, Arabic/Chinese strings) are kept as-is. Units shorter than 2 characters are mapped but never masked inside text.
- Masked spans are inflection-free placeholders, so Hindi grammar around a common-noun unit (e.g. "university") may be slightly off; this is the cost of exact matching.
- Leak matching on Hindi text should check both `unit_hi` and the original English `unit_en` (a model may leave a name in Latin script).
- 6 rows still contain a PII unit in the English `redacted_query`; the pipeline masks and translates these consistently so the leak stays measurable.

## COMETKiwi / reporting
Reference-free QE scores are not correctness probabilities; no threshold is applied unless you pass `--flag-below-score` after calibrating. Report model revision, package versions (written to `run_config.json`), chunk budget, number of flagged records, and the absence of human evaluation if applicable. `wmt22-cometkiwi-da` has license conditions.
