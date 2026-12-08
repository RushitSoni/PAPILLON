# Inference-Time Privacy Preservation via Hybrid Local–Remote LLM Architecture

M.Tech Major Project, Dhirubhai Ambani University (DA-IICT), Gandhinagar
**Author:** Rushit P. Soni · **Guides:** Dr. Manik Lal Das, Dr. Sandip Modha

This project extends [PAPILLON](https://arxiv.org/abs/2410.17127) (NAACL 2025). In PAPILLON, a trusted local LLM (Llama-3.1-8B) rewrites a user's query to remove PII, sends only the rewritten prompt to an untrusted remote LLM (GPT-4o-mini), and then combines the remote answer with the original query.

## Pipelines

| Pipeline | Idea | Quality ↑ | Leakage ↓ |
|---|---|---|---|
| Baseline (paper prompts) | PAPILLON as published | 92.0 | 8.6 |
| P1: Privacy-tier policies | Remove High / High+Medium / all PII classes | 88.6–90.2 | 2.1–17.1 |
| P2: Actor–critic loop | Local critic flags leftover PII, reviser rewrites (≤5 loops) | 88.6 | 6.6 |
| P3: LoRA fine-tuned local model | SFT on 389 judge-filtered zero-leak examples (r=32) | 90.3 | 5.4 |

All results are on PUPA-TNB (236 queries), with GPT-4o-mini as the remote model and judge.

## Extra studies
- **Hindi:** 200 IndicTrans2-translated queries and 5 local LLMs. Llama-3.1-8B leaks least (7.4%).
- **Medical (ASQ-PHI):** 1,051 synthetic clinical queries. 3.7% of PHI units leaked.

