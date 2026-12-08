"""Offline logic checks (no GPU/model needed): python selftest_offline.py [PUPA_TNB.csv]"""
import sys, re
import pandas as pd
import pupa_hindi_pipeline as P

class FakeTok:  # 1 token per whitespace word (+2 specials)
    def __call__(self, text, add_special_tokens=True, truncation=False):
        return {"input_ids": list(range(len(text.split()) + 2))}
tok = FakeTok()

# 1. newline structure survives chunking + reassembly
txt = "Dear Bob,\n\nThis is one. This is two. " + "word " * 60 + "end.\nThanks,\nRachel"
units = P.split_with_separators(txt, tok, 20)
assert all(P.token_count(tok, c) <= 20 for c, _ in units), "chunk over budget"
rebuilt = P.assemble(units, [c for c, _ in units])
assert rebuilt.split() == txt.split(), "content dropped"
assert rebuilt.count("\n\n") == 1 and rebuilt.count("\n") == 4, repr(rebuilt)

# 2. PII consistent masking round trip (case-insensitive, longest-first, word boundaries)
pii = {"rachel zheng": "रेचल झेंग", "rachel": "रेचल", "sudan": "सूडान"}
src = "Rachel Zheng met rachel in SUDAN. Mail a.b@x.com or see https://x.org/a. [REDACTED] said hi; Sudanese ok."
masked, mhi, msrc, n = P.protect(src, pii)
assert n == 3 and "Sudanese" in masked and "Rachel" not in masked, masked
out_hi, missing = P.restore(masked, mhi)
assert not missing and "रेचल झेंग" in out_hi and "सूडान" in out_hi and "a.b@x.com" in out_hi and "[REDACTED]" in out_hi
out_en, _ = P.restore(masked, msrc)
assert out_en == src, "source restore must be lossless"

# 3. validation catches lost/leaked placeholders, truncation, length collapse
assert "protected_literal_missing" in P.validate_translation("a", "b", ["x"], False)
assert "placeholder_leaked_into_output" in P.validate_translation("a", "zxqprotected0001qxz", [], False)
assert "possible_output_truncation" in P.validate_translation("a", "ब", [], True)
assert "length_ratio_out_of_range" in P.validate_translation("x" * 300, "ब" * 20, [], False)

# 4. unit parsing / script heuristics
assert P.parse_units("a||b||  ||a") == ["a", "b", "a"]
assert P.mostly_other_script("مركز الإتصالات في السعودية") and not P.mostly_other_script("hello world")

# 5. optional: real data sanity
if len(sys.argv) > 1:
    df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
    assert len(df) == len(set(range(len(df))))
    units = {u.lower() for c in df.pii_units for u in P.parse_units(c)}
    other = [c for c in ["user_query", "target_response", "redacted_query"] for v in df[c] if P.mostly_other_script(v)]
    print(f"rows={len(df)} dup_hashes={df.conversation_hash.duplicated().sum()} unique_pii_units={len(units)} "
          f"non-English-script cells={len(other)} already_hindi={sum(P.is_already_hindi(v) for v in df.user_query)}")
    biggest = max(len(v) for v in df.user_query)
    u = P.split_with_separators(df.user_query[df.user_query.str.len().idxmax()], tok, 150)
    print(f"largest cell {biggest} chars -> {len(u)} chunks (fake tokenizer)")

# 6. PreprocessedCounter counts the PREPROCESSED text via a separate processor
class FakeProc:
    def preprocess_batch(self, b, src_lang, tgt_lang=None): return [f"{src_lang} {tgt_lang} " + x.replace(",", " ,") for x in b]
c = P.PreprocessedCounter(tok, FakeProc())
assert P.token_count(c, "a, b") == len("eng_Latn hin_Deva a , b".split()) + 2
print("ALL OFFLINE CHECKS PASSED")
