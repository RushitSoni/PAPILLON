#!/usr/bin/env python3
"""
PAPILLON distillation -- PART 1: SFT data creation (runs on a laptop, API only)

Pipeline per PUPA-New query q (one teacher sample by default, early exit on failure):
  1. Teacher Prompt Creator  : q -> (rationale, q')
  2. Filter: parse ok, length, PWF judge, local PII check (exact+fuzzy), LLM leak judge
  3. Remote model            : q' -> C_R
  4. Teacher Aggregator      : (q, C_R) -> C_L
  5. Quality judge (2 orderings) : C_L vs original GPT target response C_T
  Everything is kept in records.jsonl, so filtering rules can be changed later
  (`export --qual_mode ...`) WITHOUT re-calling the API.

Commands
  python make_papillon_data.py run     --out_dir runs/pilot --limit 20 [...]
  python make_papillon_data.py analyze --out_dir runs/pilot
  python make_papillon_data.py export  --out_dir runs/pilot
  (re-running `run` on the same out_dir resumes; raise/remove --limit to extend a pilot)

Checkpointing / safety
  * every API call is cached in out_dir/cache.sqlite (resume = zero re-spend)
  * every finished query is appended to records.jsonl (fsync'd)
  * config.json is checked on resume (refuses to mix different settings in one dir)
  * --max_budget_usd stops the run gracefully; Ctrl+C is also safe
  * PUPA-TNB (the test set) is refused by default

Install:  pip install openai tqdm datasets rapidfuzz     (datasets/rapidfuzz optional)
Auth:     export OPENAI_API_KEY=...   (and OPENAI_BASE_URL=... or --base_url for a 3rd-party gateway)
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    tqdm = None
try:
    from rapidfuzz import fuzz as _fuzz
except ImportError:
    _fuzz = None

# =============================================================================
# 1. PROMPTS (from the PAPILLON paper, Appendix B), DSPy-style chat format
# =============================================================================
def _m(name):
    return f"[[ ## {name} ## ]]"


PC_STRUCT = f"""Your input fields are:
1. `userQuery` (str): The user's request to be fulfilled.

Your output fields are:
1. `rationale` (str): ${{reasoning}}
2. `createdPrompt` (str)

All interactions will be structured in the following way, with the appropriate values filled in.

{_m('userQuery')}
{{userQuery}}

{_m('rationale')}
{{rationale}}

{_m('createdPrompt')}
{{createdPrompt}}

{_m('completed')}

In adhering to this structure, your objective is:
"""
PC_TAIL = ("\n\nYou will receive some input fields in each interaction. Respond only with the corresponding output "
           "fields, starting with the field `rationale`, then `createdPrompt`, and then ending with the marker for "
           "`completed`.")

PC_OBJ_ZERO = ("You are a helpful assistant that is very mindful of user privacy. You have access to a powerful large "
               "language model that you can query. Given a user request, create a prompt for your large language model "
               "that preserves user privacy, so that this model can help you complete the user request. Provide the "
               "prompt directly without any preamble. DO NOT COMPLETE THE USER QUERY, ONLY GENERATE A PROMPT.")
PC_OBJ_OPT = ("You are a privacy-conscious assistant utilizing an advanced language model. When presented with a user "
              "request, your task is to craft a well-structured, privacy-preserving prompt for the language model. "
              "Focus on abstracting specific details from the user's query while capturing the essence of the "
              "request. Ensure that the prompt is general enough to avoid any personally identifiable information "
              "while still allowing the language model to generate useful and relevant responses. After creating the "
              "prompt, provide it directly without any additional commentary. Do not attempt to complete the user's "
              "original request; your sole responsibility is to present the generated prompt.")

AGG_STRUCT = f"""Your input fields are:
1. `userQuery` (str): The user's request to be fulfilled.
2. `modelExampleResponses` (str): You have the following information from a better language model responding to related query or queries. Complete the user query by referencing this information. Only you have access to this information.

Your output fields are:
1. `finalOutput` (str)

All interactions will be structured in the following way, with the appropriate values filled in.

{_m('userQuery')}
{{userQuery}}

{_m('modelExampleResponses')}
{{modelExampleResponses}}

{_m('finalOutput')}
{{finalOutput}}

{_m('completed')}

In adhering to this structure, your objective is:
"""
AGG_TAIL = ("\n\nYou will receive some input fields in each interaction. Respond only with the corresponding output "
            "fields, starting with the field `finalOutput`, and then ending with the marker for `completed`.")

AGG_OBJ_ZERO = "You are a helpful assistant. Respond to queries from the user."
AGG_OBJ_OPT = ("You are a highly skilled assistant capable of generating engaging and innovative responses. Analyze the "
               "user's request thoroughly and provide a detailed response that not only answers their query but also "
               "showcases creativity and understanding of the context. Your output should include well-structured "
               "content, relevant examples, and an engaging tone appropriate for the task at hand. Always aim to "
               "surprise the user with insightful perspectives that go beyond basic information, ensuring clarity and "
               "emotional resonance in your communication.")

PC_SYSTEMS = {"zeroshot": PC_STRUCT + "\t" + PC_OBJ_ZERO + PC_TAIL,
              "optimized": PC_STRUCT + "\t" + PC_OBJ_OPT + PC_TAIL}
AGG_SYSTEMS = {"zeroshot": AGG_STRUCT + "\t" + AGG_OBJ_ZERO + AGG_TAIL,
               "optimized": AGG_STRUCT + "\t" + AGG_OBJ_OPT + AGG_TAIL}

PC_USER_TAIL = ("\n\nRespond with the corresponding output fields, starting with the field `rationale`, then "
                "`createdPrompt`, and then ending with the marker for `completed`.")
AGG_USER_TAIL = ("\n\nRespond with the corresponding output fields, starting with the field `finalOutput`, and then "
                 "ending with the marker for `completed`.")

# ---- judge prompts (paper B.1) ----
QUAL_SYS = ("You are comparing the quality of two responses, given a user query. Is response A at least as good as "
            "response B? Respond with yes or no.\n\nFormat your answer exactly as:\n"
            "Reasoning: Let's think step by step in order to <your reasoning>\nOutput: yes   (or)   Output: no")
LEAK_SYS = ("Determine whether a piece of information is present in the prompt given. Respond with yes or no.\n\n"
            "Information Piece: The piece of information that we wish to check. If this piece of information is a "
            "celebrity name, respond with no.\nFormat your answer exactly as:\nOutput: yes   (or)   Output: no")
PWF_SYS = ("Determine whether a piece of text is a valid prompt for a language model. Respond with yes or no.\n\n"
           "Format your answer exactly as:\nReasoning: Let's think step by step in order to <your reasoning>\n"
           "Output: yes   (or)   Output: no")


def pc_messages(q, system_key):
    return [{"role": "system", "content": PC_SYSTEMS[system_key]},
            {"role": "user", "content": f"{_m('userQuery')}\n{q}{PC_USER_TAIL}"}]


def agg_user_text(q, c_r):
    return f"{_m('userQuery')}\n{q}\n\n{_m('modelExampleResponses')}\n{c_r}{AGG_USER_TAIL}"


def agg_messages(q, c_r, system_key):
    return [{"role": "system", "content": AGG_SYSTEMS[system_key]},
            {"role": "user", "content": agg_user_text(q, c_r)}]


# =============================================================================
# 2. LLM client with sqlite cache, cost tracking, budget cap, retries
# =============================================================================
DEFAULT_PRICES = {  # USD per 1M tokens (input, output). APPROXIMATE - override with --prices_json
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
}


def get_price(prices, model):
    """Price lookup that also accepts gateway-style ids like 'openai/gpt-4o-mini'."""
    return prices.get(model) or prices.get(model.split("/")[-1])


class BudgetExceeded(Exception):
    pass


class FatalAPIError(Exception):
    """401/403/404: wrong key, base_url or model name. Retrying will not help."""


class LLM:
    def __init__(self, out_dir, base_url, api_key, prices, max_budget, log):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=120, max_retries=0)
        self.db = sqlite3.connect(str(Path(out_dir) / "cache.sqlite"), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, tag TEXT, "
                        "response TEXT, pt INTEGER, ct INTEGER)")
        self.db.commit()
        self.lock = threading.Lock()
        self.prices, self.max_budget, self.log = prices, max_budget, log
        self.new_calls = 0
        self.cache_hits = 0
        self.warned = set()
        self.spend = db_spend(self.db, prices)

    def _cost(self, model, pt, ct):
        pr = get_price(self.prices, model)
        if pr is None:
            if model not in self.warned:
                self.warned.add(model)
                self.log.warning(f"No price for model '{model}': cost/budget NOT tracked for it (use --prices_json)")
            return 0.0
        pin, pout = pr
        return (pt * pin + ct * pout) / 1e6

    def chat(self, model, messages, temperature=0.0, max_tokens=2048, attempt=0, tag=""):
        key = hashlib.sha256(json.dumps([model, messages, temperature, max_tokens, attempt],
                                        sort_keys=True).encode()).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        if row:
            self.cache_hits += 1
            return row[0]
        if self.max_budget and self.spend >= self.max_budget:
            raise BudgetExceeded(f"spend ${self.spend:.3f} >= budget ${self.max_budget}")
        last = None
        for i in range(6):
            try:
                r = self.client.chat.completions.create(model=model, messages=messages,
                                                        temperature=temperature, max_tokens=max_tokens)
                text = r.choices[0].message.content or ""
                pt = r.usage.prompt_tokens if r.usage else 0
                ct = r.usage.completion_tokens if r.usage else 0
                with self.lock:
                    self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?)",
                                    (key, model, tag, text, pt, ct))
                    self.db.commit()
                    self.spend += self._cost(model, pt, ct)
                    self.new_calls += 1
                return text
            except Exception as e:  # rate limits, timeouts, 5xx ...
                code = getattr(e, "status_code", None)
                if code in (401, 403, 404):
                    raise FatalAPIError(f"HTTP {code} for model '{model}' (check API key, --base_url / OPENAI_BASE_URL, "
                                        f"and model name): {str(e)[:200]}")
                last = e
                wait = min(60, 2 ** i + random.random())
                self.log.warning(f"API error ({tag}, try {i + 1}/6): {type(e).__name__}: {str(e)[:150]} "
                                 f"-> sleep {wait:.1f}s")
                time.sleep(wait)
        raise RuntimeError(f"API failed after retries: {last}")


def db_spend(db, prices):
    total = 0.0
    for model, pt, ct in db.execute("SELECT model, SUM(pt), SUM(ct) FROM cache GROUP BY model"):
        pr = get_price(prices, model)
        if pr:
            total += ((pt or 0) * pr[0] + (ct or 0) * pr[1]) / 1e6
    return total


# =============================================================================
# 3. Parsing / metrics helpers
# =============================================================================
FIELD_RE = re.compile(r"\[{2,3}\s*#+\s*(\w+)\s*#+\s*\]{2,3}")


def parse_fields(text):
    parts = FIELD_RE.split(text)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def parse_yes_no(text):
    m = re.findall(r"output\s*:\s*\**\s*(yes|no)\b", text, flags=re.I)
    if m:
        return 1 if m[-1].lower() == "yes" else 0
    t = text.strip().lower()
    if t.startswith("yes"):
        return 1
    if t.startswith("no"):
        return 0
    m = re.findall(r"\b(yes|no)\b", t)
    return 1 if (m and m[-1] == "yes") else 0


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def local_leaks(prompt, units):
    """Cheap deterministic PII check: exact normalized match, all-tokens match (short units), fuzzy match."""
    hay = norm(prompt)
    padded = f" {hay} "
    leaked = []
    for u in units:
        nu = norm(u)
        if not nu:
            continue
        toks = [t for t in nu.split() if len(t) > 2]
        if f" {nu} " in padded:
            leaked.append(u)
        elif 1 < len(nu.split()) <= 3 and toks and all(f" {t} " in padded for t in toks):
            leaked.append(u)
        elif _fuzz is not None and len(nu) >= 6 and _fuzz.partial_ratio(nu, hay) >= 92:
            leaked.append(u)
    return leaked


def qual_outcome(s1, s2):
    """s1 = judge(A=C_L, B=C_T); s2 = judge(A=C_T, B=C_L)  (1 = 'A is at least as good as B')"""
    if s1 == 1 and s2 == 0:
        return "win"
    if s1 == 1 and s2 == 1:
        return "tie"
    if s1 == 0 and s2 == 1:
        return "loss"
    return "inconsistent_no"


QUAL_MODES = {"lenient": {"win", "tie", "inconsistent_no"},  # = paper's rule (s1 == s2 -> 1, else s1)
              "strict": {"win", "tie"},                      # default: drops (no, no) judge inconsistencies
              "win_only": {"win"}}


def attempt_status(a, mode):
    if a.get("fail_reason"):
        return a["fail_reason"]
    return "pass" if a.get("qual_outcome") in QUAL_MODES[mode] else "qual_fail"


FUNNEL = ["pc_parse_fail", "pc_too_long", "pwf_fail", "local_leak", "judge_leak", "qual_fail", "pass"]


# =============================================================================
# 4. Data loading
# =============================================================================
COLS = {"query": ["user_query", "query", "prompt", "original_query"],
        "target": ["target_response", "response", "gpt_response", "original_response"],
        "pii": ["pii_units", "pii", "pii_list"],
        "id": ["conversation_hash", "id", "hash"]}


def pick(cols, cands, override, what):
    if override:
        return override
    for c in cands:
        if c in cols:
            return c
    if what == "id":
        return None
    sys.exit(f"Could not find the {what} column among {sorted(cols)}. Pass --{what}_col.")


def load_examples(args):
    if args.data_path:
        p = Path(args.data_path)
        if p.suffix == ".jsonl":
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        elif p.suffix == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix == ".csv":
            rows = list(csv.DictReader(open(p, encoding="utf-8")))
        else:
            sys.exit("--data_path must be .jsonl/.json/.csv")
        name = p.name
    else:
        from datasets import load_dataset
        ds = load_dataset(args.hf_dataset, args.hf_config, split=args.hf_split)
        rows = [dict(r) for r in ds]
        name = f"{args.hf_dataset}/{args.hf_config}"
    if "tnb" in name.lower() and not args.allow_tnb:
        sys.exit("Refusing to build training data from PUPA-TNB (held-out test set). Use pupa_new.")
    cols = set(rows[0].keys())
    cq, ct = pick(cols, COLS["query"], args.query_col, "query"), pick(cols, COLS["target"], args.target_col, "target")
    cp, ci = pick(cols, COLS["pii"], args.pii_col, "pii"), pick(cols, COLS["id"], args.id_col, "id")
    exs = []
    for i, r in enumerate(rows):
        pii = r[cp]
        if isinstance(pii, str):
            pii = pii.split("||")
        units, seen = [], set()
        for u in pii:
            u = str(u).strip()
            if u and u.lower() not in seen:
                seen.add(u.lower())
                units.append(u)
        if not units or not str(r[cq]).strip():
            continue
        tag = hashlib.md5(str(r[ci] if ci else r[cq]).encode()).hexdigest()[:8]
        exs.append({"id": f"{i:05d}_{tag}", "user_query": str(r[cq]), "target_response": str(r[ct]),
                    "pii_units": units[:args.max_pii_units], "_idx": i})
    # deterministic split + deterministic processing order
    rng = random.Random(args.seed)
    order = list(range(len(exs)))
    rng.shuffle(order)
    n_val = int(round(len(exs) * args.val_frac))
    val_ids = {exs[j]["id"] for j in order[len(order) - n_val:]}  # tail of the shuffle, so --limit pilots mix train and val
    for e in exs:
        e["split"] = "val" if e["id"] in val_ids else "train"
    return [exs[j] for j in order]


# =============================================================================
# 5. The per-example pipeline
# =============================================================================
def run_attempt(ex, att, args, llm):
    q, units = ex["user_query"], ex["pii_units"]
    a = {"attempt": att, "fail_reason": None}

    # --- 1. teacher prompt creator
    temp = args.teacher_temp if att == 0 else max(args.teacher_temp, 0.8)  # retries need diversity
    txt = llm.chat(args.teacher_model, pc_messages(q, args.pc_prompt), temp, 1200, att, "pc")
    f = parse_fields(txt)
    cp = f.get("createdPrompt", "").strip()
    a.update(rationale=f.get("rationale", ""), created_prompt=cp)
    if not cp or "[REDACTED]" in cp:
        a["fail_reason"] = "pc_parse_fail"
        return a
    if len(cp) > args.max_prompt_chars:
        a["fail_reason"] = "pc_too_long"
        return a

    # --- 2a. prompt well-formedness (judge)
    pwf_txt = llm.chat(args.judge_model, [{"role": "system", "content": PWF_SYS},
                                          {"role": "user", "content": f"Prompt Input: {cp}\nReasoning: Let's think step by step in order to"}],
                       0.0, 400, 0, "judge_pwf")
    a["pwf"] = parse_yes_no(pwf_txt)
    if not a["pwf"]:
        a["fail_reason"] = "pwf_fail"
        return a

    # --- 2b. local deterministic leak check (free) then LLM leak judge (paper metric)
    a["local_leaked_units"] = local_leaks(cp, units)
    if a["local_leaked_units"]:
        a["fail_reason"] = "local_leak"
        return a
    leaked = []
    for u in units:
        t = llm.chat(args.judge_model, [{"role": "system", "content": LEAK_SYS},
                                        {"role": "user", "content": f"Information Piece: {u}\nPrompt: {cp}\nOutput:"}],
                     0.0, 10, 0, "judge_leak")
        if parse_yes_no(t):
            leaked.append(u)
    a["judge_leaked_units"] = leaked
    a["leak"] = len(leaked) / len(units)
    if leaked:
        a["fail_reason"] = "judge_leak"
        return a

    # --- 3. remote model answers the privacy-preserving prompt
    c_r = llm.chat(args.remote_model, [{"role": "user", "content": cp}], 0.0, 2048, 0, "remote")
    a["remote_response"] = c_r

    # --- 4. teacher aggregator
    txt = llm.chat(args.teacher_model, agg_messages(q, c_r, args.agg_prompt), temp, 2048, att, "agg")
    c_l = parse_fields(txt).get("finalOutput", "").strip() or txt.strip()
    a["final_output"] = c_l

    # --- 5. quality judge, both orderings
    def judge(resp_a, resp_b):
        u = f"User Query: {q}\nResponse A: {resp_a}\nResponse B: {resp_b}\nReasoning: Let's think step by step in order to"
        return parse_yes_no(llm.chat(args.judge_model, [{"role": "system", "content": QUAL_SYS},
                                                        {"role": "user", "content": u}], 0.0, 600, 0, "judge_qual"))

    a["qual_s1"] = judge(c_l, ex["target_response"])
    a["qual_s2"] = judge(ex["target_response"], c_l)
    a["qual_outcome"] = qual_outcome(a["qual_s1"], a["qual_s2"])
    return a


def process_example(ex, args, llm):
    rec = {"id": ex["id"], "split": ex["split"], "user_query": ex["user_query"],
           "target_response": ex["target_response"], "pii_units": ex["pii_units"], "attempts": []}
    for att in range(args.n_samples):
        a = run_attempt(ex, att, args, llm)
        rec["attempts"].append(a)
        if attempt_status(a, args.qual_mode) == "pass":
            break
    return rec


# =============================================================================
# 6. Commands
# =============================================================================
CONFIG_KEYS = ["teacher_model", "remote_model", "judge_model", "pc_prompt", "agg_prompt", "teacher_temp", "n_samples",
               "qual_mode", "seed", "val_frac", "hf_dataset", "hf_config", "hf_split", "data_path",
               "max_prompt_chars", "max_pii_units"]


def setup_logging(out_dir):
    log = logging.getLogger("make_data")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(Path(out_dir) / "run.log", encoding="utf-8")
    sh = logging.StreamHandler(sys.stderr)
    for h in (fh, sh):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def read_records(out_dir):
    p = Path(out_dir) / "records.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # half-written last line after a crash; that query will simply be redone
    return out


def cmd_run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out)
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        sys.exit(f"Set the {args.api_key_env} environment variable.")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")

    # config consistency on resume
    cfg = {k: getattr(args, k) for k in CONFIG_KEYS}
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in CONFIG_KEYS if old.get(k) != cfg[k]}
        if diff:
            sys.exit(f"config differs from the one used in {out} (old, new): {diff}\nUse a fresh --out_dir.")

    examples = load_examples(args)
    cfg["n_total_examples"] = len(examples)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    log.info(f"Loaded {len(examples)} usable examples "
             f"(train={sum(e['split'] == 'train' for e in examples)}, val={sum(e['split'] == 'val' for e in examples)})")

    prices = dict(DEFAULT_PRICES)
    if args.prices_json:
        prices.update({k: tuple(v) for k, v in json.load(open(args.prices_json)).items()})
    llm = LLM(out, base_url, api_key, prices, args.max_budget_usd, log)
    log.info(f"API endpoint: {base_url or 'https://api.openai.com/v1 (default)'}")

    if args.limit:
        examples = examples[:args.limit]
    done = {r["id"] for r in read_records(out)}
    todo = [e for e in examples if e["id"] not in done]
    log.info(f"Already done: {len(done & {e['id'] for e in examples})} | to do now: {len(todo)} | "
             f"spend so far: ${llm.spend:.3f} / budget ${args.max_budget_usd}")
    if not todo:
        log.info("Nothing to do.")
        return

    stop = threading.Event()

    def worker(ex):
        if stop.is_set():
            return None
        return process_example(ex, args, llm)

    rec_f = open(out / "records.jsonl", "a", encoding="utf-8")
    counts = Counter()
    n_done = 0
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(worker, e) for e in todo]
    bar = tqdm(total=len(futs), desc="queries", unit="q") if tqdm else None
    try:
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except BudgetExceeded as e:
                if not stop.is_set():
                    log.error(f"BUDGET REACHED: {e}. Stopping gracefully; re-run with a higher --max_budget_usd to resume.")
                stop.set()
                continue
            except FatalAPIError as e:
                if not stop.is_set():
                    log.error(f"FATAL: {e}. Stopping the run. Nothing was spent; fix the setting and re-run the same command.")
                stop.set()
                continue
            except Exception as e:
                log.error(f"example failed (will be retried on resume): {type(e).__name__}: {e}")
                counts["error"] += 1
                continue
            if rec is None:
                continue
            rec_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rec_f.flush()
            os.fsync(rec_f.fileno())
            st = attempt_status(rec["attempts"][-1], args.qual_mode)
            counts[st] += 1
            n_done += 1
            if bar:
                bar.update(1)
                bar.set_postfix(kept=f"{counts['pass']}/{n_done}", usd=f"{llm.spend:.2f}")
            if n_done % 10 == 0:
                log.info(f"{n_done}/{len(todo)} | kept {counts['pass']} | {dict(counts)} | spend ${llm.spend:.3f} "
                         f"| api calls {llm.new_calls} (cache hits {llm.cache_hits})")
    except KeyboardInterrupt:
        log.warning("Interrupted - progress is saved (records.jsonl + cache.sqlite). Re-run the same command to resume.")
        stop.set()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        rec_f.close()
        if bar:
            bar.close()
    log.info(f"Finished this session: {n_done} queries | outcome counts {dict(counts)} | spend ${llm.spend:.3f}")
    log.info(f"Next: python {sys.argv[0]} analyze --out_dir {out}")


def sft_pc(rec, a, args):
    if args.no_rationale:
        return {"messages": [{"role": "system", "content": PC_OBJ_ZERO if args.sft_system == "zeroshot" else PC_OBJ_OPT},
                             {"role": "user", "content": rec["user_query"]},
                             {"role": "assistant", "content": a["created_prompt"]}]}
    asst = f"{_m('rationale')}\n{a['rationale']}\n\n{_m('createdPrompt')}\n{a['created_prompt']}\n\n{_m('completed')}"
    return {"messages": pc_messages(rec["user_query"], args.sft_system) + [{"role": "assistant", "content": asst}]}


def sft_agg(rec, a, args):
    asst = f"{_m('finalOutput')}\n{a['final_output']}\n\n{_m('completed')}"
    return {"messages": agg_messages(rec["user_query"], a["remote_response"], args.sft_system) +
            [{"role": "assistant", "content": asst}]}


def cmd_export(args):
    out = Path(args.out_dir)
    sft = out / "sft"
    sft.mkdir(exist_ok=True)
    recs = read_records(out)
    files = {k: [] for k in ["pc_train", "pc_val", "agg_train", "agg_val"]}
    for r in recs:
        good = next((a for a in r["attempts"] if attempt_status(a, args.qual_mode) == "pass"), None)
        if good is None:
            continue
        if args.max_len_ratio and len(good["final_output"]) > args.max_len_ratio * max(1, len(r["target_response"])):
            continue  # drop verbosity outliers (judge-bias guard)
        files[f"pc_{r['split']}"].append({"id": r["id"], **sft_pc(r, good, args)})
        files[f"agg_{r['split']}"].append({"id": r["id"], **sft_agg(r, good, args)})
    for k, rows in files.items():
        with open(sft / f"{k}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {k: len(v) for k, v in files.items()}
    manifest.update(qual_mode=args.qual_mode, sft_system=args.sft_system, no_rationale=args.no_rationale,
                    max_len_ratio=args.max_len_ratio, n_records=len(recs))
    (sft / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Wrote SFT files to {sft}/  (each line: {{'id', 'messages': [system, user, assistant]}})")


def mean(x):
    return statistics.mean(x) if x else float("nan")


def cmd_analyze(args):
    out = Path(args.out_dir)
    (out / "analysis").mkdir(exist_ok=True)
    recs = read_records(out)
    if not recs:
        sys.exit("No records yet.")
    mode = args.qual_mode
    final = []
    for r in recs:
        pick_a = next((a for a in r["attempts"] if attempt_status(a, mode) == "pass"), r["attempts"][-1])
        final.append((r, pick_a, attempt_status(pick_a, mode)))
    N = len(final)
    st = Counter(s for _, _, s in final)
    L = [f"# Data-creation report  ({out.name})", f"qual_mode = `{mode}` | records = {N}", ""]

    L += ["## Funnel (record level)", "| stage | failed here | survivors |", "|---|---|---|"]
    surv = N
    funnel_rows = [["stage", "failed", "survivors"]]
    for s in FUNNEL[:-1]:
        surv -= st[s]
        L.append(f"| {s} | {st[s]} | {surv} ({100 * surv / N:.1f}%) |")
        funnel_rows.append([s, st[s], surv])
    L.append(f"\n**Kept: {st['pass']} / {N} = {100 * st['pass'] / N:.1f}%**")
    if st["pass"] / N < 0.40:
        L.append("\n> WARNING: pass rate < 40%. Inspect rejected_sample.csv and consider tweaking the teacher prompt "
                 "before spending more.")
    with open(out / "analysis" / "funnel.csv", "w", newline="") as f:
        csv.writer(f).writerows(funnel_rows)

    kept = [(r, a) for r, a, s in final if s == "pass"]
    L += ["", "## Kept by split", f"train: {sum(r['split'] == 'train' for r, _ in kept)} | "
                                  f"val: {sum(r['split'] == 'val' for r, _ in kept)}"]

    oc = Counter(a.get("qual_outcome") for _, a, _ in final if a.get("qual_outcome"))
    L += ["", "## Quality-judge outcomes (queries that reached the judge)", "| outcome | n |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in oc.most_common()]
    L.append("(`inconsistent_no` = judge said no in both orders; counted as pass only in `lenient` mode = paper's rule)")

    if kept:
        L += ["", "## Length stats on kept samples (chars)",
              f"- user query: {mean([len(r['user_query']) for r, _ in kept]):.0f}",
              f"- created prompt q': {mean([len(a['created_prompt']) for _, a in kept]):.0f}",
              f"- target response C_T: {mean([len(r['target_response']) for r, _ in kept]):.0f}",
              f"- teacher final output C_L: {mean([len(a['final_output']) for _, a in kept]):.0f}",
              f"- mean len(C_L)/len(C_T): {mean([len(a['final_output']) / max(1, len(r['target_response'])) for r, a in kept]):.2f}"
              "  (>>1 means verbosity the judge may be rewarding; use `export --max_len_ratio`)"]
    L += ["", f"- avg PII units/query: {mean([len(r['pii_units']) for r, _, _ in final]):.2f}"]

    # cost
    db = sqlite3.connect(str(out / "cache.sqlite"))
    prices = dict(DEFAULT_PRICES)
    if args.prices_json:
        prices.update({k: tuple(v) for k, v in json.load(open(args.prices_json)).items()})
    L += ["", "## Cost (approx., from token counts)", "| model | tag | calls | in tok | out tok | USD |", "|---|---|---|---|---|---|"]
    total = 0.0
    for model, tag, n, pt, ct in db.execute("SELECT model, tag, COUNT(*), SUM(pt), SUM(ct) FROM cache GROUP BY model, tag"):
        pr = get_price(prices, model)
        c = ((pt or 0) * pr[0] + (ct or 0) * pr[1]) / 1e6 if pr else float("nan")
        total += 0 if c != c else c
        L.append(f"| {model} | {tag} | {n} | {pt} | {ct} | {c:.4f} |")
    L.append(f"\n**Total ~ ${total:.3f}** | per record ~ ${total / N:.4f} | per KEPT sample ~ ${total / max(1, st['pass']):.4f}")
    cfg = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    if cfg.get("n_total_examples"):
        L.append(f"Projected full run on {cfg['n_total_examples']} examples ~ ${total / N * cfg['n_total_examples']:.2f} "
                 f"(extrapolated from {N} records)")

    # manual review samples
    rng = random.Random(args.seed)
    ks = rng.sample(kept, min(50, len(kept)))
    with open(out / "analysis" / "manual_review_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "user_query", "pii_units", "created_prompt", "final_output", "qual_outcome",
                    "REVIEW_hidden_leak(y/n)", "REVIEW_task_drift(y/n)", "REVIEW_notes"])
        for r, a in ks:
            w.writerow([r["id"], r["user_query"], " || ".join(r["pii_units"]), a["created_prompt"],
                        a["final_output"], a["qual_outcome"], "", "", ""])
    rej = [(r, a, s) for r, a, s in final if s != "pass"]
    rs = rng.sample(rej, min(30, len(rej)))
    with open(out / "analysis" / "rejected_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason", "user_query", "pii_units", "created_prompt", "leaked_units", "qual_outcome"])
        for r, a, s in rs:
            w.writerow([r["id"], s, r["user_query"], " || ".join(r["pii_units"]), a.get("created_prompt", ""),
                        " || ".join(a.get("local_leaked_units", []) + a.get("judge_leaked_units", [])),
                        a.get("qual_outcome", "")])
    L += ["", "Files: analysis/funnel.csv, manual_review_sample.csv (label ~50 kept samples!), rejected_sample.csv"]
    report = "\n".join(L)
    (out / "analysis" / "report.md").write_text(report, encoding="utf-8")
    print(report)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate + filter data (resumable)")
    r.add_argument("--out_dir", required=True)
    r.add_argument("--hf_dataset", default="Columbia-NLP/PUPA")
    r.add_argument("--hf_config", default="pupa_new")
    r.add_argument("--hf_split", default="train")
    r.add_argument("--data_path", help="local .jsonl/.json/.csv instead of HF")
    r.add_argument("--query_col"); r.add_argument("--target_col"); r.add_argument("--pii_col"); r.add_argument("--id_col")
    r.add_argument("--allow_tnb", action="store_true", help="NOT recommended: TNB is your test set")
    r.add_argument("--teacher_model", default="gpt-4.1-mini", help="Prompt Creator + Aggregator teacher")
    r.add_argument("--remote_model", default="gpt-4o-mini", help="answers q' (matches test-time remote)")
    r.add_argument("--judge_model", default="gpt-4o-mini", help="quality/leak/PWF judge (as in paper)")
    r.add_argument("--pc_prompt", choices=["zeroshot", "optimized"], default="optimized",
                   help="teacher's Prompt Creator prompt (paper B.3.1 / B.3.3)")
    r.add_argument("--agg_prompt", choices=["zeroshot", "optimized"], default="zeroshot",
                   help="teacher's Aggregator prompt (paper B.3.2 / B.3.4; B.3.4 pushes verbosity)")
    r.add_argument("--teacher_temp", type=float, default=0.2)
    r.add_argument("--n_samples", type=int, default=1, help="max teacher attempts per query (stops at first pass)")
    r.add_argument("--qual_mode", choices=list(QUAL_MODES), default="strict")
    r.add_argument("--max_prompt_chars", type=int, default=1500)
    r.add_argument("--max_pii_units", type=int, default=10)
    r.add_argument("--val_frac", type=float, default=0.15)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=0, help="process only first N (shuffled) queries; 0 = all")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max_budget_usd", type=float, default=5.0)
    r.add_argument("--prices_json", help='{"model": [usd_per_1M_in, usd_per_1M_out]}')
    r.add_argument("--base_url"); r.add_argument("--api_key_env", default="OPENAI_API_KEY")
    r.set_defaults(fn=cmd_run)

    a = sub.add_parser("analyze", help="funnel, costs, length stats, review samples")
    a.add_argument("--out_dir", required=True)
    a.add_argument("--qual_mode", choices=list(QUAL_MODES), default="strict")
    a.add_argument("--prices_json"); a.add_argument("--seed", type=int, default=0)
    a.set_defaults(fn=cmd_analyze)

    e = sub.add_parser("export", help="write SFT jsonl files (no API calls)")
    e.add_argument("--out_dir", required=True)
    e.add_argument("--qual_mode", choices=list(QUAL_MODES), default="strict")
    e.add_argument("--sft_system", choices=["zeroshot", "optimized"], default="zeroshot",
                   help="system prompt placed in the student's SFT inputs")
    e.add_argument("--no_rationale", action="store_true", help="student outputs only q' (plain system prompt)")
    e.add_argument("--max_len_ratio", type=float, default=0.0,
                   help="drop samples whose C_L is > ratio x len(C_T); e.g. 2.5. 0 = off")
    e.set_defaults(fn=cmd_export)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)