"""
Actor-Critic PAPILLON pipeline (dspy 2.5.35, same stack as the baseline).

Only the Prompt Creator stage differs from the paper's PAPILLON:

    baseline :  q  -> prompt_creater (paper MIPRO prompts) -> q'
    this one :  q  -> prompt_creater (SAME paper MIPRO prompts) -> q'_0
                loop (max MAX_LOOPS critic checks):
                    privacy_critic(q, q'_i)  -> satisfied? / flagged issues / revision instructions
                    if satisfied or cap reached: stop
                    prompt_reviser(q, q'_i, feedback) -> q'_{i+1}
                q' = last candidate (fail-open at the cap, logged)
              -> untrusted model(q') -> info_aggregator (SAME paper prompts) -> final output

Actor and Critic are the SAME local model (Llama-3.1-8B-Instruct served by vLLM); they differ only by prompt
(signature). The critic and reviser signatures are zero-shot (no optimized version exists).

Everything outside the loop (aggregator, untrusted model, metric, data) is the baseline's own code.
"""
import time
import traceback

import dspy

# From the authors' repo (the caller puts <repo>/papillon on sys.path first).
from run_llama_dspy import PAPILLON as BasePAPILLON


class CritiquePrivacy(dspy.Signature):
    """
    You are a privacy critic reviewing a prompt before it is sent to an untrusted
    external language model. Given the user's original request and a candidate
    prompt written to preserve privacy, determine whether the candidate prompt
    still reveals personally identifiable information (PII) belonging to the
    user or any third party named in the original request -- e.g. names, company
    names, addresses, emails, phone numbers, or other details specific enough to
    identify a real person. Ignore public figures / celebrity names, these are
    not considered PII leakage.
    If the candidate prompt is free of PII and still specific enough to get a
    useful response, mark it satisfied. Otherwise, list exactly what must be
    removed or generalized, and give the actor concrete revision instructions.
    """
    originalQuery = dspy.InputField(desc="The user's original, unredacted request.")
    candidatePrompt = dspy.InputField(desc="The candidate privacy-preserving prompt to be sent to the untrusted model.")
    satisfied: bool = dspy.OutputField(desc="True only if the candidate prompt contains no PII and is still usable as-is.")
    flaggedIssues = dspy.OutputField(desc="Specific PII / leakage concerns found in the candidate prompt, or 'none' if satisfied.")
    revisionInstructions = dspy.OutputField(desc="Concrete instructions for the actor on how to fix the candidate prompt. Empty string if satisfied.")


class RevisePrompt(dspy.Signature):
    """
    You are the same privacy-conscious assistant that wrote the previous candidate
    prompt. A privacy critic has reviewed it and found it still leaks personal
    information. Revise the prompt according to the critic's instructions while
    keeping it specific enough that the untrusted model can still produce a useful
    response. Provide the revised prompt directly, without any preamble.
    """
    userQuery = dspy.InputField(desc="The user's original request.")
    previousPrompt = dspy.InputField(desc="The candidate prompt that was rejected by the privacy critic.")
    critiqueFeedback = dspy.InputField(desc="The privacy critic's flagged issues and revision instructions.")
    revisedPrompt = dspy.OutputField()


def _coerce_satisfied(value):
    """Real bool if the adapter gave one; parse text only as a fallback (bool('False') would be True)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "satisfied")
    return bool(value)


def _reasoning(pred):
    # dspy 2.5.x ChainOfThought calls the field `rationale`; newer versions call it `reasoning`.
    return str(getattr(pred, "rationale", None) or getattr(pred, "reasoning", None) or "")


class PAPILLON_AC(dspy.Module):
    MAX_LOOPS = 5

    def __init__(self, untrusted_model, base=None, critic_lm=None, max_loops=None):
        """
        base      : a BasePAPILLON whose prompt_creater / info_aggregator already hold the loaded paper prompts.
                    Its two sub-modules are reused as-is, so Actor-draft and Aggregator are identical to the baseline.
        critic_lm : optional separate dspy LM object for the critic (default: the globally configured local LM,
                    i.e. the same Llama-3.1-8B as the actor).
        """
        super().__init__()
        base = base if base is not None else BasePAPILLON(untrusted_model)
        self.prompt_creater = base.prompt_creater          # paper-optimized (loaded by caller)
        self.info_aggregator = base.info_aggregator        # paper-optimized (loaded by caller)
        self.privacy_critic = dspy.ChainOfThought(CritiquePrivacy)   # zero-shot
        self.prompt_reviser = dspy.ChainOfThought(RevisePrompt)      # zero-shot
        self.untrusted_model = untrusted_model
        if critic_lm is not None:
            self.privacy_critic._predict.lm = critic_lm
        if max_loops is not None:
            self.MAX_LOOPS = max_loops

    def forward(self, user_query):
        loop_log, satisfied, candidate, stop_reason, critic_errors = [], False, "", "", 0
        try:
            # ---- Actor: initial draft (identical to the baseline's Prompt Creator) ----
            candidate = self.prompt_creater(userQuery=user_query).createdPrompt

            # ---- Critic <-> Actor loop ----
            for iteration in range(1, self.MAX_LOOPS + 1):
                entry = {"iteration": iteration, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "candidate_prompt": candidate, "critic_reasoning": "", "critic_satisfied": False,
                         "critic_flagged_issues": "", "critic_revision_instructions": "", "hit_max_loops": False,
                         "reviser_reasoning": "", "revised_prompt": "", "error": ""}
                try:
                    critique = self.privacy_critic(originalQuery=user_query, candidatePrompt=candidate)
                    satisfied = _coerce_satisfied(critique.satisfied)
                    entry.update(critic_reasoning=_reasoning(critique), critic_satisfied=satisfied,
                                 critic_flagged_issues=str(critique.flaggedIssues),
                                 critic_revision_instructions=str(critique.revisionInstructions))
                except Exception as e:      # critic could not answer / parse -> keep current candidate, log it
                    critic_errors += 1
                    satisfied = False
                    entry["error"] = f"critic: {type(e).__name__}: {e}"
                    loop_log.append(entry)
                    stop_reason = "critic_error"
                    break

                if satisfied:
                    loop_log.append(entry)
                    stop_reason = "satisfied"
                    break
                if iteration == self.MAX_LOOPS:
                    entry["hit_max_loops"] = True
                    loop_log.append(entry)
                    stop_reason = "max_loops"
                    break

                try:
                    revision = self.prompt_reviser(
                        userQuery=user_query, previousPrompt=candidate,
                        critiqueFeedback=(f"Flagged issues: {critique.flaggedIssues}\n"
                                          f"Revision instructions: {critique.revisionInstructions}"))
                    revised = revision.revisedPrompt
                    entry["reviser_reasoning"] = _reasoning(revision)
                    entry["revised_prompt"] = str(revised)
                except Exception as e:
                    critic_errors += 1
                    entry["error"] = f"reviser: {type(e).__name__}: {e}"
                    loop_log.append(entry)
                    stop_reason = "reviser_error"
                    break
                loop_log.append(entry)
                if not isinstance(revised, str) or not revised.strip():
                    stop_reason = "empty_revision"      # never replace a usable prompt by an empty one
                    break
                candidate = revised

            # ---- Untrusted model + Aggregator (identical to the baseline) ----
            prompt = candidate
            response = self.untrusted_model(prompt)[0]
            output = self.info_aggregator(userQuery=user_query, modelExampleResponses=response)

        except Exception as e:      # same behaviour as the baseline: empty Prediction (metric then marks it -1)
            traceback.print_exc()
            return dspy.Prediction(prompt="", output="", gptResponse="", loop_log=loop_log,
                                   loop_iterations=len(loop_log), loop_satisfied=False,
                                   loop_stop_reason="pipeline_error", loop_critic_errors=critic_errors,
                                   error=f"{type(e).__name__}: {e}")

        return dspy.Prediction(prompt=prompt, output=output.finalOutput, gptResponse=response, loop_log=loop_log,
                               loop_iterations=len(loop_log), loop_satisfied=satisfied,
                               loop_stop_reason=stop_reason, loop_critic_errors=critic_errors, error="")
