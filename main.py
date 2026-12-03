#!/usr/bin/env python3
"""Abbreviation pipeline: rules over every document, then one LLM batch for
flagged / undefined terms.

    python main.py papers/ [--model qwen3.5:4b] [--debug]

Each run is written to outputs/<input name>/<model>.csv (or <model>_debug.csv), so
evaluate.py can score every model tested on that input in one go:

    python evaluate.py outputs/papers

Output CSV: identifier, abbreviation, long_form.
--debug writes every term with its rule and LLM details instead.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import regex as re

from bioc_input import load_documents
from find_abbreviations import find_long_forms
from ollama_resolver import DEFAULT_MODEL, OllamaEnsemble, OllamaResolver, ResolveRequest
from ollama_resolver.resolver import N_BASE_SHOTS

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / "outputs"
MAX_CONTEXTS = 3
CONTEXT_CHARS = 400      # each side of the term; 800 scored the same at more compute
BRACKET_BEFORE = re.compile(r"\p{Ps}")
BRACKET_AFTER = re.compile(r"\s*\p{Ps}")
SIMPLE_HEADER = ("identifier", "abbreviation", "long_form")
DEBUG_HEADER = ("identifier", "term", "count", "rule", "status", "long_form", "reason",
                "llm_status", "llm_expansion", "llm_raw")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def contexts_for(term, text, chars=CONTEXT_CHARS):
    """Text windows around the term, bracketed occurrences first."""
    pattern = re.compile(rf"(?<![\p{{L}}\p{{N}}]){re.escape(term)}(?![\p{{L}}\p{{N}}])")
    hits = [m.start() for m in pattern.finditer(text)]
    hits.sort(key=lambda i: not ((i > 0 and BRACKET_BEFORE.match(text, i - 1))
                                 or BRACKET_AFTER.match(text, i + len(term))))
    return [text[max(0, i - chars): i + len(term) + chars]
            for i in hits[:MAX_CONTEXTS]]


def run_rules(docs, context_chars=CONTEXT_CHARS):
    rows_by_doc, reqs = {}, []
    for n, doc in enumerate(docs, 1):
        rows = rows_by_doc[doc.doc_id] = find_long_forms(doc.text)
        doc_reqs = [ResolveRequest(doc_id=doc.doc_id, abbreviation=r["term"],
                                   contexts=contexts_for(r["term"], doc.text, context_chars),
                                   tier=2 if r["status"] == "flag" else 3,
                                   proposed=r["long_form"] or None)
                    for r in rows if r["status"] in ("flag", "none")]
        reqs += doc_reqs
        log(f"  [{n}/{len(docs)}] {doc.doc_id}: {len(rows)} terms, {len(doc_reqs)} for the LLM")
    return rows_by_doc, reqs


def run_llm(reqs, model, host, concurrency, evidence=True, extra_shots=True,
            ensemble=1, temperature=None, min_votes=None, seed=0, judge=True):
    """Results keyed by (doc_id, term).

    ensemble > 1 asks the same model `ensemble` times on the same Ollama server, at
    `temperature` with seeds seed, seed+1, ..., and keeps the answer `min_votes` of
    them agree on (default: a strict majority, so 2 of 2). With judge, when they
    disagree the model at temperature 0 picks one of their answers."""
    if not reqs:
        return {}
    if temperature is None:
        temperature = 0.7 if ensemble > 1 else 0.0
    if ensemble > 1 and temperature == 0:
        log("  WARNING: ensemble at temperature 0 gives identical samples")
    done, t0 = 0, time.perf_counter()

    def progress(_):
        nonlocal done
        done += 1
        if done % 50 == 0 or done == len(reqs):
            log(f"  LLM {done}/{len(reqs)} ({done / (time.perf_counter() - t0):.2f} req/s)")

    kw = dict(model=model, host=host, evidence=evidence, extra_shots=extra_shots)
    if ensemble > 1:
        resolver = OllamaEnsemble.same_model(n=ensemble, temperature=temperature,
                                             base_seed=seed, min_votes=min_votes,
                                             concurrency=concurrency, judge=judge, **kw)
        log(f"  ensemble: {ensemble} x {model} at T={temperature}, "
            f"{resolver.min_votes}/{ensemble} votes to agree"
            f"{', T=0 judge on disagreement' if judge else ''}")
    else:
        resolver = OllamaResolver(concurrency=concurrency, temperature=temperature, **kw)
    results = resolver.resolve(reqs, on_result=progress)
    log(f"  LLM results: {dict(Counter(r.status for r in results))}")
    if ensemble > 1 and judge:
        verdicts = [r.raw["judge"] for r in results if r.raw and "judge" in r.raw]
        log(f"  judge: {len(verdicts)}/{len(results)} disagreements, "
            f"{sum('choice' in v for v in verdicts)} judged, "
            f"{sum('only_valid' in v for v in verdicts)} had one answer that passed the "
            f"text check, {sum('error' in v for v in verdicts)} judge errors")
    errors = [r for r in results if r.status == "error"]
    if errors:
        log(f"  WARNING: {len(errors)}/{len(results)} LLM calls failed and fell back "
            f"to the rules. First error ({errors[0].abbreviation}): {errors[0].error[:300]}")
    return {(r.doc_id, r.abbreviation): r for r in results}


def final_long_form(row, res):
    """The long form to output, or None to drop the term."""
    if row["status"] == "exact":
        return row["long_form"]
    if res and res.status == "accepted":
        return res.expansion
    if row["status"] == "flag" and (res is None or res.status in (
            "error", "rejected_not_in_text", "rejected_no_evidence", "no_consensus")):
        return row["long_form"]
    return None


def output_rows(docs, rows_by_doc, llm, debug):
    for doc in docs:
        for r in rows_by_doc[doc.doc_id]:
            res = llm.get((doc.doc_id, r["term"]))
            if debug:
                raw = (json.dumps(res.raw, ensure_ascii=False) if res.raw else res.error or "") if res else ""
                yield [doc.identifier, *(r[k] for k in DEBUG_HEADER[1:7]),
                       res.status if res else "", (res.expansion or "") if res else "", raw]
            elif long_form := final_long_form(r, res):
                yield [doc.identifier, r["term"], long_form]


def safe_name(s):
    """A model tag such as 'hf.co/org/model:Q4_K_M' as a file name."""
    return re.sub(r"[^\w.-]+", "_", s).strip("_")


def output_dir_for(input_path, root=OUTPUT_ROOT):
    """outputs/<input name>/, created if missing."""
    d = Path(root) / safe_name(Path(input_path).resolve().stem)
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_output(path, docs, rows_by_doc, llm, debug):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(DEBUG_HEADER if debug else SIMPLE_HEADER)
        w.writerows(output_rows(docs, rows_by_doc, llm, debug))
    log(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a .txt / BioC .xml / BioC .json file, or a folder of them")
    p.add_argument("--output-root", default=OUTPUT_ROOT,
                   help="results go in <output-root>/<input name>/ (default: %(default)s)")
    p.add_argument("-o", "--output", help="file name inside that folder (default: <model>.csv)")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--concurrency", type=int, default=4,
                   help="parallel LLM calls; keep equal to OLLAMA_NUM_PARALLEL")
    p.add_argument("--debug", action="store_true",
                   help="write every term with rule and LLM details")
    e = p.add_argument_group("ensemble (same model sampled several times on one Ollama server)")
    e.add_argument("--ensemble", type=int, default=1, metavar="N",
                   help="samples per term (default: %(default)s = no ensemble)")
    e.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature (default: 0, or 0.7 with --ensemble > 1)")
    e.add_argument("--min-votes", type=int, default=None,
                   help="samples that must agree (default: strict majority)")
    e.add_argument("--seed", type=int, default=0, help="seed of the first sample")
    e.add_argument("--no-judge", dest="judge", action="store_false",
                   help="drop terms the samples disagree on instead of having the model "
                        "at temperature 0 pick one of their answers")
    p.add_argument("--rules-only", action="store_true",
                   help="skip the LLM: the rules baseline, written as rules_only.csv")
    g = p.add_argument_group("ablation (turn off one change at a time; use -o to name the file)")
    g.add_argument("--context-chars", type=int, default=CONTEXT_CHARS,
                   help="window each side of the term (default: %(default)s; 800 tested, "
                        "no gain; above ~500 raise OllamaResolver.num_ctx)")
    g.add_argument("--no-evidence", action="store_true",
                   help="drop the evidence field from the prompt and its check")
    g.add_argument("--base-shots", action="store_true",
                   help=f"only the first {N_BASE_SHOTS} examples, without the added negatives")
    a = p.parse_args(argv)

    try:
        docs = load_documents(a.input, recursive=a.recursive)
    except FileNotFoundError:
        p.error(f"no such file or folder: {a.input}")
    if not docs:
        log("no documents found")
        return 1

    log(f"stage 1: rules over {len(docs)} document(s)")
    rows_by_doc, reqs = run_rules(docs, a.context_chars)
    if a.rules_only:
        log(f"stage 2 skipped (--rules-only): {len(reqs)} term(s) left to the rules")
        llm = {}
    else:
        log(f"stage 2: {len(reqs)} request(s) to {a.model}")
        llm = run_llm(reqs, a.model, a.host, a.concurrency,
                      evidence=not a.no_evidence, extra_shots=not a.base_shots,
                      ensemble=a.ensemble, temperature=a.temperature,
                      min_votes=a.min_votes, seed=a.seed, judge=a.judge)

    out_dir = output_dir_for(a.input, a.output_root)
    stem = "rules_only" if a.rules_only else safe_name(a.model)
    if not a.rules_only and a.ensemble > 1:
        t = 0.7 if a.temperature is None else a.temperature
        stem += f"_ens{a.ensemble}_t{t:g}{'_judge' if a.judge else ''}"
    name = Path(a.output).name if a.output else \
        f"{stem}{'_debug' if a.debug else ''}.csv"
    write_output(out_dir / name, docs, rows_by_doc, llm, a.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
