"""Ensemble of LLM samples, combined by vote, with a judge for disagreements.

Each member is an OllamaResolver: a (model, host, temperature, seed). Members that
share a host share that Ollama server, so the same model on the same GPU is loaded
once and the members' requests run in its parallel slots (OLLAMA_NUM_PARALLEL);
only the KV cache grows, not the weights. To use a second GPU later, start a second
Ollama server pinned to it and give those members its host:

    CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve

When the members disagree, a judge (the same model at temperature 0) is shown the
text and the members' answers and picks one of them.
"""
from __future__ import annotations

import asyncio
import json
import string
from collections import Counter
from dataclasses import dataclass, replace

from .resolver import (SYSTEM, OllamaResolver, ResolveRequest, ResolveResult,
                       _json_part, _match, _request_block)

# Answers that failed the text check, or calls that failed, are never offered to the judge.
_NOT_CANDIDATES = {"error", "rejected_not_in_text", "rejected_no_evidence"}

JUDGE_TASK = """
### YOUR TURN: CHOOSE BETWEEN ANSWERS
{request}
CANDIDATE ANSWERS (EACH IN THE OUTPUT FORMAT ABOVE):
{candidates}
TASK: SEVERAL ANSWERS WERE GIVEN FOR THIS TERM. PICK THE ONE THAT FOLLOWS THE RULES ABOVE.
- A LONG FORM IS ONLY RIGHT IF THE TEXT LINKS IT TO THE TERM; OTHERWISE THE UNDEFINED ANSWER IS RIGHT
- BETWEEN TWO LONG FORMS, PICK THE ONE WITH EXACTLY THE RIGHT BOUNDARIES
- YOU MUST PICK ONE OF THE CANDIDATES; DO NOT WRITE A NEW ANSWER
OUTPUT FORMAT (STRICT, REPLACES THE ONE ABOVE): {{"choice": {letters}}}
""".strip()


def _key(r: ResolveResult) -> tuple:
    """Answers that count as the same vote: accepted answers by normalised long
    form, everything else by status."""
    if r.status == "accepted":
        return r.status, _match(r.expansion or "")
    return (r.status,)


def _groups(results: list[ResolveResult]) -> list[list[ResolveResult]]:
    """Members' answers grouped by _key, most votes first (failed calls left out)."""
    groups: dict[tuple, list[ResolveResult]] = {}
    for r in results:
        if r.status != "error":
            groups.setdefault(_key(r), []).append(r)
    return sorted(groups.values(), key=len, reverse=True)


def _pick(group: list[ResolveResult], raw: dict) -> ResolveResult:
    """One result for a group; members may write the same long form with different
    case or plural, so keep the most common spelling."""
    exp = Counter(r.expansion for r in group).most_common(1)[0][0]
    return ResolveResult(group[0].doc_id, group[0].abbreviation, group[0].status, exp, raw)


def vote(req: ResolveRequest, results: list[ResolveResult], min_votes: int) -> ResolveResult:
    """The answer at least `min_votes` members agree on, or status 'no_consensus'.

    Failed calls abstain. A tie for the most votes is no consensus.
    """
    ranked = _groups(results)
    raw = {
        "votes": {": ".join(_key(g[0])): len(g) for g in ranked},
        "members": [r.raw if r.raw is not None else {"error": r.error} for r in results],
    }
    if not ranked:
        return ResolveResult(req.doc_id, req.abbreviation, "error", raw=raw,
                             error=next((r.error for r in results if r.error), None))
    top = ranked[0]
    if len(top) < min_votes or (len(ranked) > 1 and len(ranked[1]) == len(top)):
        return ResolveResult(req.doc_id, req.abbreviation, "no_consensus", raw=raw)
    return _pick(top, raw)


def judge_prompt(judge: OllamaResolver, req: ResolveRequest,
                 candidates: list[ResolveResult]) -> tuple[str, list[str]]:
    """(prompt, letters). The rules and examples come first, the same prefix the
    members used, so Ollama reuses its cache."""
    letters = list(string.ascii_uppercase[:len(candidates)])
    exclude = set() if judge.evidence else {"evidence"}
    lines = [f"{l}: " + json.dumps({k: v for k, v in c.raw.items() if k not in exclude},
                                   ensure_ascii=False)
             for l, c in zip(letters, candidates)]
    task = JUDGE_TASK.format(request=_request_block(req), candidates="\n".join(lines),
                             letters=" | ".join(f'"{l}"' for l in letters))
    return f"{judge._prefix}\n---\n{task}", letters


async def choose(judge: OllamaResolver, req: ResolveRequest,
                 candidates: list[ResolveResult]) -> tuple[int | None, str | None]:
    """(index of the chosen candidate, error)."""
    prompt, letters = judge_prompt(judge, req, candidates)
    schema = {"type": "object", "required": ["choice"],
              "properties": {"choice": {"type": "string", "enum": letters}}}
    err = None
    for _ in range(judge.retries + 1):
        try:
            resp = await judge._client.chat(
                model=judge.model,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": prompt}],
                format=schema, think=judge._think, keep_alive=judge.keep_alive,
                options=judge._options())
            content = resp.message.content
            choice = json.loads(_json_part(content)).get("choice")
            if choice in letters:
                return letters.index(choice), None
            err = f"bad choice: {content!r}"
        except Exception as e:      # noqa: BLE001 - any failure falls back to no_consensus
            err = f"{type(e).__name__}: {e}"
    return None, err


@dataclass
class OllamaEnsemble:
    members: list[OllamaResolver]
    min_votes: int | None = None        # default: a strict majority of the members
    concurrency: int = 4                # parallel calls per Ollama server (host);
                                        # keep equal to that server's OLLAMA_NUM_PARALLEL
    judge: OllamaResolver | None = None     # asked only when the vote has no consensus;
                                            # picks one of the members' answers

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an ensemble needs at least one member")
        if self.min_votes is None:
            self.min_votes = len(self.members) // 2 + 1
        if not 1 <= self.min_votes <= len(self.members):
            raise ValueError(f"min_votes must be 1..{len(self.members)}, got {self.min_votes}")

    @classmethod
    def same_model(cls, n: int = 2, temperature: float = 0.7, base_seed: int = 0,
                   min_votes: int | None = None, concurrency: int = 4,
                   judge: bool = True, **resolver_kwargs) -> "OllamaEnsemble":
        """n samples of one model on one Ollama server (one GPU), seeds base_seed..
        With judge, the same model at temperature 0 picks between disagreeing answers."""
        members = [OllamaResolver(temperature=temperature, seed=base_seed + i, **resolver_kwargs)
                   for i in range(n)]
        j = OllamaResolver(temperature=0.0, **resolver_kwargs) if judge else None
        return cls(members, min_votes=min_votes, concurrency=concurrency, judge=j)

    async def _settle(self, req, results, res, sem) -> ResolveResult:
        """Replace a no_consensus result with the judge's pick of the members' answers."""
        candidates = [g for g in _groups(results) if g[0].status not in _NOT_CANDIDATES]
        if not candidates:
            return res                  # every answer failed the text check
        if len(candidates) == 1:        # the others failed the text check or the call
            return _pick(candidates[0], {**res.raw, "judge": {"only_valid": True}})
        reps = [g[0] for g in candidates]
        async with sem:
            i, err = await choose(self.judge, req, reps)
        if i is None:
            return replace(res, raw={**res.raw, "judge": {"error": err}})
        return _pick(candidates[i], {**res.raw, "judge": {
            "choice": string.ascii_uppercase[i],
            "candidates": [": ".join(_key(r)) for r in reps]}})

    def resolve(self, reqs, on_result=None) -> list[ResolveResult]:
        """One voted result per request, in request order. on_result gets each voted
        result as it completes."""
        async def run_all():
            hosts = {m.host for m in self.members}
            if self.judge:
                hosts.add(self.judge.host)
            sems = {h: asyncio.Semaphore(self.concurrency) for h in hosts}

            async def ask(member, req):
                async with sems[member.host]:
                    return await member.resolve_one(req)

            async def run(req):
                results = await asyncio.gather(*(ask(m, req) for m in self.members))
                res = vote(req, results, self.min_votes)
                if res.status == "no_consensus" and self.judge:
                    res = await self._settle(req, results, res, sems[self.judge.host])
                if on_result:
                    on_result(res)
                return res

            return await asyncio.gather(*(run(r) for r in reqs))

        return asyncio.run(run_all())
