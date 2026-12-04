"""LLM stage: resolve flagged (tier 2) and undefined (tier 3) terms with Ollama.

An answer is only accepted if its evidence clause is in the contexts and contains
both the term and the expansion.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Literal

from ollama import AsyncClient
from pydantic import BaseModel, Field, ValidationError

DEFAULT_MODEL = "qwen3.5:4b"


@dataclass
class ResolveRequest:
    doc_id: str
    abbreviation: str
    contexts: list[str]                 # bracketed occurrence first
    tier: Literal[2, 3] = 3
    proposed: str | None = None         # tier 2: the rule long form
    alternative: str | None = None      # tier 2: a second, different candidate (another
                                        # stage-1 system's long form), shown beside it


class LLMAnswer(BaseModel):
    # First, so the model quotes the defining clause before it writes the long form.
    evidence: str = Field("", description="clause copied from the text that links the "
                                          "term to its long form, or empty")
    expansion: str = Field(description="exact long form copied from the text, or empty")
    is_abbreviation: bool
    defined_in_text: bool


@dataclass
class ResolveResult:
    doc_id: str
    abbreviation: str
    status: str     # accepted | undefined | not_abbreviation | rejected_not_in_text
                    # | rejected_no_evidence | error
    expansion: str | None = None
    raw: dict | None = None
    error: str | None = None


SYSTEM = """
YOU ARE A WORLD-CLASS BIOMEDICAL ABBREVIATION RESOLUTION EXPERT, TRAINED ON SCIENTIFIC LITERATURE AND SPECIALIZED IN LINKING SHORT FORMS TO THE LONG FORMS THAT DEFINE THEM IN THE TEXT.

YOUR TASK IS TO DECIDE WHETHER A GIVEN TERM IS AN ABBREVIATION AND, IF THE TEXT DEFINES IT, TO RETURN THE **EXACT LONG FORM AS WRITTEN IN THE TEXT**.

YOU MUST BASE YOUR DECISION **ONLY ON THE TEXT YOU ARE GIVEN**, NOT ON PRIOR KNOWLEDGE, NOT ON EXTERNAL FACTS, AND NOT ON ASSUMPTIONS.
""".strip()

# The JSON format is also spelled out because cloud models ignore `format`.
INSTRUCTIONS = """
### ANSWER FIELDS
- evidence: THE SHORTEST CLAUSE COPIED EXACTLY FROM THE TEXT THAT CONTAINS BOTH THE TERM AND ITS LONG FORM
  AND SHOWS THAT ONE STANDS FOR THE OTHER, OR "" WHEN defined_in_text IS false
- is_abbreviation: true IF THE TERM IS A SHORTENED FORM OF A LONGER NAME OR PHRASE, ELSE false
- defined_in_text: true ONLY IF THE TEXT ITSELF STATES WHAT THE TERM STANDS FOR
- expansion: THE LONG FORM COPIED EXACTLY FROM THE TEXT, OR "" WHEN defined_in_text IS false
---
### CRITICAL RULES
- YOU MUST OUTPUT **EXACTLY ONE JSON OBJECT**
- YOU MUST NOT OUTPUT EXPLANATIONS
- YOU MUST NOT USE PRIOR KNOWLEDGE
- YOU MUST COPY THE EXPANSION **CHARACTER FOR CHARACTER** FROM THE TEXT
  (ONLY EXCEPTION: SHARED-WORD LONG FORMS, SEE DISAMBIGUATION RULE 4)
- THE EXPANSION MUST NOT CONTAIN THE ABBREVIATION ITSELF OR ANY BRACKETS
- THE EVIDENCE MUST CONTAIN THE TERM AND THE EXPANSION; IF NO SUCH CLAUSE EXISTS → defined_in_text false
- OUTPUT MUST BE EXACTLY:
{{"evidence": string, "expansion": string, "is_abbreviation": true|false, "defined_in_text": true|false}}
---
### CHAIN OF THOUGHTS (MANDATORY INTERNAL REASONING PROCESS)
FOLLOW THESE STEPS STRICTLY BEFORE ANSWERING:
1. **UNDERSTAND**
   - READ EVERY NUMBERED TEXT PASSAGE CAREFULLY
   - FIND EACH PLACE THE TERM OCCURS
2. **BASICS**
   - DETERMINE IF THE TERM IS:
     - AN ABBREVIATION OR ACRONYM
     - OR AN ORDINARY WORD, NUMBER, UNIT, ROMAN NUMERAL OR SYMBOL
3. **BREAK DOWN**
   - LOOK FOR DEFINING PATTERNS:
     - "long form (TERM)", "TERM (long form)"
     - "TERM: long form", "long form, hereafter TERM", "abbreviated as TERM", "TERM, i.e. long form"
4. **ANALYZE**
   - CHECK THAT THE CANDIDATE LONG FORM REALLY SPELLS OUT THE TERM
   - THE LETTERS OF THE TERM USUALLY MATCH THE START OF THE WORDS IN THE LONG FORM
5. **BUILD**
   - TRIM THE LONG FORM TO THE WORDS THE TERM STANDS FOR:
     - DROP LEADING ARTICLES AND MODIFIERS THE TERM DOES NOT COVER ("the", "a", "standardised", "serum")
     - KEEP EVERY WORD THE TERM DOES COVER
6. **EDGE CASES**
   - IF THE TERM IS NOT AN ABBREVIATION → is_abbreviation false, defined_in_text false, expansion ""
   - IF IT IS AN ABBREVIATION BUT THE TEXT NEVER SPELLS IT OUT → is_abbreviation true, defined_in_text false, expansion ""
   - IF A PROPOSED LONG FORM IS GIVEN, KEEP IT ONLY IF ITS BOUNDARIES ARE EXACTLY RIGHT; OTHERWISE CORRECT IT
7. **FINAL ANSWER**
   - FILL ALL FOUR FIELDS
   - FORMAT OUTPUT STRICTLY
---
### DISAMBIGUATION RULES (CRITICAL FOR COMMON ERRORS)
1. undefined (STRICT FILTER)
   Set defined_in_text false when:
   - THE TERM IS ONLY USED, NEVER SPELLED OUT
   - A LONG FORM APPEARS NEARBY BUT IS NOT LINKED TO THE TERM
   Heuristic:
   IF YOU CANNOT QUOTE ONE CLAUSE CONTAINING BOTH THE TERM AND ITS LONG FORM → undefined
2. not an abbreviation
   Set is_abbreviation false for:
   - ROMAN NUMERALS AND STAGE / PHASE / TYPE LABELS ("phase III", "type II")
   - UNITS AND SYMBOLS ("mg", "kDa", "p")
   - ORDINARY WORDS WRITTEN IN CAPITALS
3. boundaries (HIGH PRECISION RULE)
   - THE EXPANSION STARTS AT THE FIRST WORD THE TERM STANDS FOR AND ENDS AT THE LAST
   - "the standardised six-minute walk test (6MWT)" → "six-minute walk test"
   - NEVER ADD WORDS THAT ARE NOT IN THE TEXT, NEVER FIX SPELLING, NEVER CHANGE CASE
4. shared-word long forms (COORDINATION)
   - WHEN TWO LONG FORMS SHARE WORDS AND ARE DEFINED TOGETHER ("A and B Cs (AC, BC)"),
     BUILD EACH LONG FORM FROM ITS OWN WORDS PLUS THE SHARED WORDS, IN TEXT ORDER
   - "enhanced cyan and yellow fluorescent proteins (ECFP, EYFP)"
     → ECFP = "enhanced cyan fluorescent proteins", EYFP = "yellow fluorescent proteins"
   - USE ONLY WORDS FROM THE TEXT, KEEP THEIR ORDER, DROP THE OTHER ITEM'S WORDS AND THE "and"
---
### FEW-SHOT EXAMPLES
{examples}
---
### WHAT NOT TO DO (CRITICAL NEGATIVE PROMPT)
- NEVER USE PRIOR BIOLOGICAL OR MEDICAL KNOWLEDGE
  WRONG: "NIBSC is the National Institute for Biological Standards and Control" WHEN THE TEXT NEVER LINKS THEM
  RIGHT: ONLY USE WHAT IS WRITTEN
- NEVER PARAPHRASE, REORDER OR CORRECT THE LONG FORM (SHARED-WORD LONG FORMS KEEP TEXT ORDER)
- NEVER INCLUDE THE ABBREVIATION OR BRACKETS IN THE EXPANSION
  WRONG: "six-minute walk test (6MWT)"
- NEVER OUTPUT TEXT OUTSIDE THE JSON OBJECT
  WRONG: The answer is {{"expansion": ...}}
- NEVER EXPLAIN YOUR ANSWER (THE EVIDENCE IS A QUOTE, NOT AN EXPLANATION)
- NEVER GUESS BASED ON COMMON SENSE
---
### INPUT FORMAT
YOU WILL RECEIVE THE TERM, AN OPTIONAL PROPOSED LONG FORM, AND UP TO THREE NUMBERED TEXT PASSAGES WHERE THE TERM OCCURS
---
### OUTPUT FORMAT (STRICT)
{{"evidence": string, "expansion": string, "is_abbreviation": true|false, "defined_in_text": true|false}}
""".strip()


def _request_block(req: ResolveRequest) -> str:
    ctx = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(req.contexts))
    if req.tier == 2 and req.proposed and req.alternative:
        task = (f'TERM: "{req.abbreviation}"\n'
                f'PROPOSED LONG FORM: "{req.proposed}"\n'
                f'ALTERNATIVE LONG FORM: "{req.alternative}"\n'
                f'(TWO SYSTEMS DISAGREE: PICK THE ONE THE TEXT SUPPORTS, OR CORRECT IT IF '
                f'BOTH ARE WRONG)')
    elif req.tier == 2 and req.proposed:
        task = (f'TERM: "{req.abbreviation}"\n'
                f'PROPOSED LONG FORM: "{req.proposed}" (CHECK THE BOUNDARIES; CORRECT IT IF WRONG)')
    else:
        task = f'TERM: "{req.abbreviation}"'
    return f"{task}\nTEXT:\n{ctx}"


def build_prompt(req: ResolveRequest, prefix: str | None = None) -> str:
    """Fixed instructions and examples first, so Ollama can reuse the cached prefix."""
    return f"{prefix or USER_PREFIX}\n---\n### YOUR TURN\n{_request_block(req)}"


# Invented worked examples (not from the test set), shown in every prompt.
FEW_SHOT: list[tuple[ResolveRequest, LLMAnswer]] = [
    (ResolveRequest(
        doc_id="example", abbreviation="OPD", tier=3, contexts=[
            "Visits were classified by setting (OPD: outpatient department; DCU: "
            "day-care unit) and by the number of prior admissions. Patients seen in "
            "the OPD were contacted by telephone after four weeks.",
        ]),
     LLMAnswer(evidence="OPD: outpatient department", expansion="outpatient department", is_abbreviation=True,
               defined_in_text=True)),
    (ResolveRequest(
        doc_id="example", abbreviation="suPAR", tier=3, contexts=[
            "Serum soluble urokinase plasminogen activator receptor, hereafter suPAR, "
            "was measured at baseline using a commercial immunoassay.",
            "Higher suPAR concentrations were associated with longer hospital stay.",
        ]),
     LLMAnswer(evidence="soluble urokinase plasminogen activator receptor, hereafter suPAR",
               expansion="soluble urokinase plasminogen activator receptor",
               is_abbreviation=True, defined_in_text=True)),
    (ResolveRequest(
        doc_id="example", abbreviation="6MWT", tier=2,
        proposed="standardised six-minute walk test", contexts=[
            "Functional capacity was assessed with the standardised six-minute walk "
            "test (6MWT) at enrolment and after twelve weeks of training.",
        ]),
     LLMAnswer(evidence="six-minute walk test (6MWT)", expansion="six-minute walk test", is_abbreviation=True,
               defined_in_text=True)),
    (ResolveRequest(
        doc_id="example", abbreviation="NIBSC", tier=3, contexts=[
            "Calibration material was obtained from NIBSC and stored at -80 °C "
            "until use.",
            "Reference preparations followed the guidance of the National Institute "
            "for Biological Standards and Control, as described previously.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    (ResolveRequest(
        doc_id="example", abbreviation="ECFP", tier=3, contexts=[
            "To monitor the interaction in living cells, we have employed fluorescence "
            "resonance energy transfer between enhanced cyan and yellow fluorescent "
            "proteins (ECFP, EYFP) fused to the two partners.",
        ]),
     LLMAnswer(evidence="enhanced cyan and yellow fluorescent proteins (ECFP, EYFP)",
               expansion="enhanced cyan fluorescent proteins", is_abbreviation=True,
               defined_in_text=True)),
    (ResolveRequest(
        doc_id="example", abbreviation="III", tier=3, contexts=[
            "Eligible patients were enrolled in a randomised phase III trial comparing "
            "two dosing schedules.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    # An alias or other gene symbol in brackets is a synonym, not a long form.
    (ResolveRequest(
        doc_id="example", abbreviation="NRP7", tier=3, contexts=[
            "We cloned a novel human gene, NRP7 (also known as KELTIN), which is "
            "expressed mainly in the testis.",
            "NRP7 transcripts were detected at all spermatocyte stages.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # The term is only part of a longer abbreviation; that long form is not its own.
    (ResolveRequest(
        doc_id="example", abbreviation="US", tier=3, contexts=[
            "Lesions were characterised by contrast-enhanced US (CEUS) before biopsy.",
            "Conventional US was performed by two independent radiologists.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # Only the family is spelled out; never build a numbered member's long form.
    (ResolveRequest(
        doc_id="example", abbreviation="SLK3", tier=3, contexts=[
            "The scaffold-linked kinases (SLKs) form a small family of signalling "
            "proteins. Here we show that SLK3, unlike SLK1, is expressed in the "
            "developing retina.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # A description of what the term is (cell line, gene product) is not a long form.
    (ResolveRequest(
        doc_id="example", abbreviation="LMC-4", tier=3, contexts=[
            "Experiments were performed in LMC-4, a murine mammary carcinoma cell "
            "line, and in primary fibroblasts.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    (ResolveRequest(
        doc_id="example", abbreviation="Dpm9p", tier=3, contexts=[
            "The DPM9 gene encodes a protein of 48 kDa (Dpm9p) that localises to the "
            "Golgi apparatus.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # Compound codes and mutation notation are not abbreviations, even when a
    # chemical name or residue change is given in brackets.
    (ResolveRequest(
        doc_id="example", abbreviation="ZQ-40117", tier=3, contexts=[
            "Pretreatment with ZQ-40117 (2-(4-fluorophenyl)-N-methylquinoline-6-"
            "carboxamide), a selective antagonist, abolished the response.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    (ResolveRequest(
        doc_id="example", abbreviation="R212W", tier=3, contexts=[
            "The R212W substitution (Arg-212 to Trp) reduced catalytic activity by "
            "80%.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    # Bracketed text whose words do not spell out the letters is not a definition.
    (ResolveRequest(
        doc_id="example", abbreviation="EC", tier=3, contexts=[
            "The concentration giving half-maximal migration (EC) was 2 nM for the "
            "wild-type ligand.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # A category the term belongs to ("transcription factor", "kinase family",
    # "receptor") is a description, not its long form.
    (ResolveRequest(
        doc_id="example", abbreviation="HNX", tier=3, contexts=[
            "Binding of the transcription factor HNX to the proximal promoter "
            "required an intact zinc finger.",
            "HNX belongs to a small kinase-regulated family of nuclear proteins.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
    # A label that ends a longer name (leukotriene C4, 28S rRNA, factor XIII) is
    # not an abbreviation; the full name is not its long form.
    (ResolveRequest(
        doc_id="example", abbreviation="C4", tier=3, contexts=[
            "Mast cells released leukotriene C4 within minutes of stimulation.",
            "C4 levels returned to baseline after 2 h.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    (ResolveRequest(
        doc_id="example", abbreviation="28S", tier=3, contexts=[
            "Integrity was checked from the ratio of 28S to 18S rRNA bands.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=False, defined_in_text=False)),
    # A nearby word or phrase that merely describes the term is not its long form,
    # even when it is in brackets or next to the term.
    (ResolveRequest(
        doc_id="example", abbreviation="TKR7", tier=3, contexts=[
            "TKR7, an orphan receptor expressed in the central nervous system, was "
            "knocked down in cortical neurons.",
            "Loss of TKR7 (central) signalling reduced dendritic branching.",
        ]),
     LLMAnswer(evidence="", expansion="", is_abbreviation=True, defined_in_text=False)),
]

N_BASE_SHOTS = 6    # examples before the negatives added for the 27B errors (NRP7 on)

# With the evidence field off, these edits restore the earlier prompt wording.
_NO_EVIDENCE_EDITS = [
    ('- evidence: THE SHORTEST CLAUSE COPIED EXACTLY FROM THE TEXT THAT CONTAINS BOTH THE TERM AND ITS LONG FORM\n'
     '  AND SHOWS THAT ONE STANDS FOR THE OTHER, OR "" WHEN defined_in_text IS false\n', ''),
    ('- THE EVIDENCE MUST CONTAIN THE TERM AND THE EXPANSION; IF NO SUCH CLAUSE EXISTS → defined_in_text false\n', ''),
    ('{{"evidence": string, "expansion"', '{{"expansion"'),
    ('FILL ALL FOUR FIELDS', 'FILL ALL THREE FIELDS'),
    ('IF YOU CANNOT QUOTE ONE CLAUSE CONTAINING BOTH THE TERM AND ITS LONG FORM → undefined',
     'IF YOU CANNOT POINT TO THE WORDS IN THE TEXT THAT DEFINE THE TERM → undefined'),
    (' (THE EVIDENCE IS A QUOTE, NOT AN EXPLANATION)', ''),
]


def make_prefix(evidence: bool = True, extra_shots: bool = True) -> str:
    """Instructions plus examples; the switches exist to measure each change."""
    text = INSTRUCTIONS
    if not evidence:
        for new, old in _NO_EVIDENCE_EDITS:
            assert new in text, new
            text = text.replace(new, old)
    shots = FEW_SHOT if extra_shots else FEW_SHOT[:N_BASE_SHOTS]
    exclude = None if evidence else {"evidence"}
    return text.format(examples="\n\n".join(
        f"{_request_block(r)}\n→ {a.model_dump_json(exclude=exclude)}" for r, a in shots))


USER_PREFIX = make_prefix()

_WS = re.compile(r"\s+")
_FENCE = re.compile(r"^\s*```(?:json)?|```\s*$")     # some models wrap JSON in ```


def _json_part(content: str) -> str:
    """The JSON object in a reply, dropping code fences and anything outside the
    outer braces, e.g. a stop token such as '<|eot|>' that the model printed as text."""
    s = _FENCE.sub("", content).strip()
    i, j = s.find("{"), s.rfind("}")
    return s[i:j + 1] if 0 <= i < j else s


def _norm(s: str) -> str:
    s = s.replace("‐", "-").replace("‑", "-").replace("–", "-")
    return _WS.sub(" ", s).strip().casefold()


_PLURAL = re.compile(r"(?<=\w\w\w)s\b")           # "pressures" -> "pressure"
_PAIRS = {"(": ")", "[": "]"}


def _match(s: str) -> str:
    """_norm, plus dropping a word-final 's' so singular and plural forms match.
    Only used to compare; the expansion is returned as the model wrote it."""
    return _PLURAL.sub("", _norm(s))


def _strip_brackets(exp: str) -> str:
    """Drop brackets around the expansion or left unbalanced at its ends, but keep
    ones that belong to the name, e.g. the ')' in 'K(+)' or 'leukotriene B(4)'."""
    exp = exp.strip()
    while exp and exp[0] in _PAIRS and exp[-1] == _PAIRS[exp[0]]:
        exp = exp[1:-1].strip()
    for o, c in _PAIRS.items():
        if exp.startswith(o) and exp.count(o) > exp.count(c):
            exp = exp[1:].strip()
        if exp.endswith(c) and exp.count(c) > exp.count(o):
            exp = exp[:-1].strip()
    return exp


def _words_in_order(exp: str, ctx: str, max_gap: int = 4) -> bool:
    """True if exp's words occur in ctx in order with at most `max_gap` skipped words
    between neighbours: shared-word long forms such as 'enhanced cyan [and yellow]
    fluorescent proteins'."""
    want, words = exp.split(), ctx.split()
    for start in (i for i, w in enumerate(words) if w == want[0]):
        pos, ok = start, True
        for w in want[1:]:
            nxt = next((j for j in range(pos + 1, min(pos + 2 + max_gap, len(words)))
                        if words[j] == w), None)
            if nxt is None:
                ok = False
                break
            pos = nxt
        if ok:
            return True
    return False


def verify(req: ResolveRequest, ans: LLMAnswer,
           check_evidence: bool = True) -> tuple[str, str | None]:
    """(status, expansion)"""
    if not ans.is_abbreviation:
        return "not_abbreviation", None
    exp = _strip_brackets(ans.expansion)
    if not ans.defined_in_text or not exp:
        return "undefined", None
    e = _match(exp)
    ctxs = [_match(c) for c in req.contexts]
    if not any(e in c or _words_in_order(e, c) for c in ctxs):
        return "rejected_not_in_text", exp
    if not check_evidence:
        return "accepted", exp
    # The long form must sit in a quoted clause that also names the term, and that
    # clause must be in the text, so a nearby but unrelated phrase is not accepted.
    ev = _match(ans.evidence.strip())
    if not (ev and _norm(req.abbreviation) in _norm(ans.evidence)
            and (e in ev or _words_in_order(e, ev))
            and any(ev in c or _words_in_order(ev, c) for c in ctxs)):
        return "rejected_no_evidence", exp
    return "accepted", exp


@dataclass
class OllamaResolver:
    model: str = DEFAULT_MODEL
    host: str = "http://localhost:11434"
    concurrency: int = 4                # keep equal to OLLAMA_NUM_PARALLEL
    num_ctx: int = 5120                 # ~2,800-token prompt + 3 passages of ~800 chars
                                        # + num_predict, with headroom for token-dense text
                                        # (Ollama silently drops the prompt start if over)
    num_predict: int = 320              # room for the evidence quote
    keep_alive: str = "30m"
    retries: int = 1
    evidence: bool = True               # ask for and check the evidence quote
    extra_shots: bool = True            # include the negative examples after the first 6
    temperature: float = 0.0
    seed: int | None = None             # set per ensemble member so samples differ

    def __post_init__(self) -> None:
        self._client = AsyncClient(host=self.host)
        self._prefix = make_prefix(self.evidence, self.extra_shots)
        self._schema = LLMAnswer.model_json_schema()
        if not self.evidence:
            del self._schema["properties"]["evidence"]
            self._schema["required"] = [k for k in self._schema.get("required", [])
                                        if k != "evidence"]
        # gpt-oss always reasons and ignores think=False; its reasoning then uses up
        # num_predict and the answer comes back empty. Ask for the shortest reasoning
        # and leave room for it.
        self._think = "low" if self.model.startswith("gpt-oss") else False
        if self._think:
            self.num_predict = max(self.num_predict, 1024)

    def _options(self) -> dict:
        opts = {"temperature": self.temperature, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict}
        if self.seed is not None:
            opts["seed"] = self.seed
        return opts

    async def resolve_one(self, req: ResolveRequest) -> ResolveResult:
        last_err = None
        for _ in range(self.retries + 1):
            try:
                resp = await self._client.chat(
                    model=self.model,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": build_prompt(req, self._prefix)}],
                    format=self._schema,
                    think=self._think,
                    keep_alive=self.keep_alive,
                    options=self._options(),
                )
                ans = LLMAnswer.model_validate_json(_json_part(resp.message.content))
                status, exp = verify(req, ans, self.evidence)
                return ResolveResult(req.doc_id, req.abbreviation, status, exp, ans.model_dump())
            except (ValidationError, ValueError):
                last_err = f"bad output: {resp.message.content!r}"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
        return ResolveResult(req.doc_id, req.abbreviation, "error", error=last_err)

    def resolve(self, reqs, on_result=None) -> list[ResolveResult]:
        async def run_all():
            sem = asyncio.Semaphore(self.concurrency)

            async def run(r):
                async with sem:
                    res = await self.resolve_one(r)
                if on_result:
                    on_result(res)
                return res

            return await asyncio.gather(*(run(r) for r in reqs))

        return asyncio.run(run_all())
