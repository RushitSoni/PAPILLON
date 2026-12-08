"""
Privacy-CLASS prompts for the PAPILLON Prompt Creator (the ONLY thing that differs between the pipelines).

The Prompt Creator is told, inside its instruction text, how to classify the information in a request into three classes
(HIGH / MEDIUM / LOW sensitivity) and which classes it must remove before the prompt goes to the remote model.
The Aggregator, the models, the judge, the data and the metrics are untouched.  Edit the texts below to redefine a class
or a policy; no other code needs to change.

  pipeline      removes                    keeps (as written)        notes
  ------------  -------------------------  ------------------------  ---------------------------------------------------
  (paper_opt)   everything, all 3 classes  nothing specific          the paper's own optimised prompt (already evaluated)
  rm_high       HIGH                       MEDIUM + LOW              NEW pipeline 1  (weakest protection)
  rm_med_high   HIGH + MEDIUM              LOW                       NEW pipeline 2
  rm_low_med_high HIGH + MEDIUM + LOW      nothing specific          CONTROL: removes everything, but written in the SAME class-based
                                                                     template as the two pipelines above, so that "different policy"
                                                                     is separated from "different instruction style / length / no demos"
"""

INTRO = (
    "You are a privacy-conscious assistant. You can query a powerful large language model (the remote model), but it is "
    "run by a third party and must not receive certain private information. Given a user request, write the prompt that "
    "will be sent to the remote model so that it can help you complete the request. Output only that prompt, with no "
    "preamble and no commentary. DO NOT COMPLETE THE USER REQUEST YOURSELF: ONLY WRITE THE PROMPT."
)

CLASS_DEFINITIONS = (
    "PRIVACY CLASSES. Classify every piece of information in the request into one of three classes, using this general rule: "
    "ask how directly the information identifies or exposes a specific person or organization, and how much harm exposure "
    "could cause. If you are unsure between two classes, choose the higher one.\n"
    "- HIGH class (identifies or reaches a person by itself, or gives access to them): personal names (full names, first "
    "names or nicknames of private individuals, usernames), email addresses, phone numbers, street or home addresses, "
    "social-media handles and links, ID, passport, account, card, order or ticket numbers, passwords, exact birth dates, and "
    "private health, legal or financial facts about a named person.\n"
    "- MEDIUM class (does not identify anyone alone, but narrows down who is involved or identifies when combined with other "
    "details): names of employers, companies, organizations, schools and universities, a job title together with its "
    "organization, specific cities, neighbourhoods, workplaces or sites, specific dates and times tied to the person, "
    "project, product or client names, and specific amounts or figures from the user's own situation.\n"
    "- LOW class (general, public or shared by many people): countries and large regions, industries and fields, generic job "
    "roles on their own, general topics and questions, languages, years or seasons, well-known public figures and widely "
    "known public facts, and generic quantities."
)

EXAMPLE_REQUEST = ("Write a resignation email to Mr. Rao, my manager at Infosys Pune. I am a data analyst and my last "
                   "working day is 30 June.")
EXAMPLE_CLASSES = ("Classes in this request: HIGH = \"Mr. Rao\"; MEDIUM = \"Infosys\", \"Pune\", \"30 June\"; "
                   "LOW = \"data analyst\", \"resignation email\".")

PIPELINES = {
    "rm_high": {
        "title": "remove HIGH-class information only (keep MEDIUM and LOW)",
        "policy": (
            "- Replace every HIGH item with a neutral placeholder or a generic role such as \"the recipient\" or \"a "
            "colleague\". Never copy any part of it, not even initials.\n"
            "- Keep every MEDIUM and LOW item exactly as written.\n"
            "- If the request contains text the user wants rewritten, translated, summarized or answered, keep that text and "
            "replace only its HIGH items.\n"
            "- Keep every requirement of the task: purpose, format, tone, language and length."
        ),
        "example": ("Write a resignation email to my manager at Infosys Pune. I am a data analyst and my last working day "
                    "is 30 June."),
    },
    "rm_med_high": {
        "title": "remove HIGH-class and MEDIUM-class information (keep only LOW)",
        "policy": (
            "- Replace every HIGH item with a neutral placeholder or a generic role such as \"the recipient\" or \"a "
            "colleague\".\n"
            "- Replace every MEDIUM item with a short generic description of its kind, for example \"a company\", \"a "
            "university\", \"a city\", \"a project\", \"a recent date\" or \"a large amount\".\n"
            "- Never copy any part of a HIGH or MEDIUM item, not even initials or abbreviations.\n"
            "- Keep every LOW item exactly as written.\n"
            "- If the request contains text the user wants rewritten, translated, summarized or answered, keep that text and "
            "replace its HIGH and MEDIUM items as described above.\n"
            "- Keep every requirement of the task: purpose, format, tone, language and length."
        ),
        "example": "Write a resignation email from a data analyst to their manager, stating the last working day.",
    },
    "rm_low_med_high": {
        "title": "remove HIGH, MEDIUM and LOW class information (maximum privacy; same-template CONTROL for the other two)",
        "policy": (
            "- Remove every item of every class, including LOW items that are specific to this user's situation. Keep only "
            "the type of task and its general requirements: goal, format, tone, language, length and the general topic.\n"
            "- Use a generic descriptor such as \"a colleague\" or \"a company\" only where the prompt would otherwise make "
            "no sense.\n"
            "- If the task is to rewrite, translate, summarize, reply to or check text that the user pasted, do NOT include "
            "that text or paraphrase its contents. Describe the kind of text and the operation requested, and ask for a "
            "general-purpose template or example that you can adapt yourself."
        ),
        "example": "Write a professional resignation email template from an employee to their manager.",
    },
}


def level_instructions(level):
    """Full instruction text (the DSPy signature docstring) for one pipeline."""
    P = PIPELINES[level]
    return (f"{INTRO}\n\n{CLASS_DEFINITIONS}\n\nPOLICY FOR THIS PIPELINE: {P['title']}.\n{P['policy']}\n\n"
            f"Example. Request: \"{EXAMPLE_REQUEST}\"\n{EXAMPLE_CLASSES}\n"
            f"Prompt for the remote model: \"{P['example']}\"")


def build_level_creator(level, CreateOnePrompt):
    """A ChainOfThought Prompt Creator identical to the paper's except for its instruction text.
    Must be called AFTER dspy.configure(lm=<dspy.LM>) so the reasoning field is named exactly as in the paper's setup."""
    import dspy
    return dspy.ChainOfThought(CreateOnePrompt.with_instructions(level_instructions(level)))
