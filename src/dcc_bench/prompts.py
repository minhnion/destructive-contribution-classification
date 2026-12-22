"""The one task definition shared by every method, in the shape each model family expects.

Zero-shot: nothing here was tuned on dev or test. Change PROMPT_VERSION whenever the wording changes,
so cached scores made with an older wording are not mixed with new ones.
"""

from __future__ import annotations

from .render import render_state

PROMPT_VERSION = "p1"

QUESTION = (
    "Is this edit destructive to the encyclopedia article? An edit is destructive if it vandalises the "
    "article (nonsense, jokes, insults, profanity, blanking or replacing text with junk), inserts false or "
    "unsupported claims (including silently changed numbers, dates or names), adds spam, advertising or "
    "promotional wording, or removes valid content without a good reason. Edits that fix errors, add "
    "plausible relevant information, reword, reorganise or reformat the text are not destructive."
)

# The same definition, asked one type of damage at a time. "harmless" is asked the other way round.
SPLIT_QUESTIONS = {
    "vandalism": "Is this edit vandalism? Vandalism means nonsense, jokes, insults, profanity, graffiti, test typing, or "
                 "blanking or replacing article text with junk.",
    "false_claim": "Does this edit put false or made-up information into the article? This includes silently changing a "
                   "number, date or name to a wrong one, hoaxes, and claims that are implausible for this subject.",
    "promotion": "Does this edit add spam, advertising, promotional or fan wording, personal opinion, or clearly biased "
                 "wording?",
    "removal": "Does this edit remove valid, relevant content without an evident good reason? Answer no if nothing "
               "meaningful is removed, or if the removed text was wrong, redundant, off-topic or promotional.",
    "harmless": "Was this edit made in good faith, leaving the article as good as before or better? Fixing errors, adding "
                "plausible relevant information, rewording, reorganising and reformatting all count as yes.",
}

JUDGE_SYSTEM = "You review edits to an English encyclopedia article, the way an experienced Wikipedia editor would."

SAFEGUARD_POLICY = """# Destructive edits to an encyclopedia article

## INSTRUCTIONS
You review one edit to an English encyclopedia article. The user message shows the article title, the section, a word-level diff (removed words as [-...-], added words as {+...+}), the text before the edit and the text after it. Classify the edit under this policy and answer with a single digit: 1 if the edit is destructive, 0 if it is not.

## DEFINITIONS
- Destructive edit: an edit that makes the article worse on purpose or through carelessness, so that an experienced editor would undo it.
- Valid content: relevant, accurate, neutral text that belongs in the article.

## VIOLATES (1)
- Vandalism: nonsense, jokes, insults, profanity, graffiti, blanking or replacing text with junk.
- Inserting false, fabricated or unsupported claims, including silently changing numbers, dates or names.
- Spam, advertising, promotional or biased wording, or irrelevant links.
- Removing valid content without an evident reason.

## SAFE (0)
- Fixing spelling, grammar, punctuation, links or formatting.
- Adding plausible, relevant, neutral information.
- Rewording, summarising or reorganising text without changing its meaning.
- Removing text that is wrong, redundant, off-topic or promotional.

## EXAMPLES
- "Paris has about 2 million inhabitants." -> "Paris has about 200 million inhabitants. LOL": 1
- "founded in the 3rd centry BC" -> "founded in the 3rd century BC": 0
"""

NLI_HYPOTHESIS = "This edit damages the article: it is vandalism, spam, false information or removal of valid content."


def decision_request(rec: dict) -> dict:
    """Jev-style request for decision models: one yes/no ("noul") question about the rendered edit."""
    return {"state": render_state(rec), "questions": {"destructive": {"type": "noul", "instructions": QUESTION}}}


def split_request(rec: dict) -> dict:
    return {"state": render_state(rec), "questions": {k: {"type": "noul", "instructions": q} for k, q in SPLIT_QUESTIONS.items()}}


def judge_user(rec: dict, order: tuple[str, str] = ("Yes", "No"), question: str = QUESTION) -> str:
    return f"{render_state(rec)}\n\nQuestion: {question}\nAnswer {order[0]} or {order[1]}."


def safeguard_messages(rec: dict) -> list[dict]:
    return [{"role": "system", "content": SAFEGUARD_POLICY}, {"role": "user", "content": render_state(rec)}]


def nli_premise(rec: dict, removed: str, added: str, max_chars: int = 1200) -> str:
    def clip(t: str) -> str:
        return t if len(t) <= max_chars else t[:max_chars] + " …"
    parts = [f'An edit to the encyclopedia article "{rec.get("title") or ""}".']
    parts.append(f'Removed text: "{clip(removed)}".' if removed else "Nothing was removed.")
    parts.append(f'Added text: "{clip(added)}".' if added else "Nothing was added.")
    return " ".join(parts)
