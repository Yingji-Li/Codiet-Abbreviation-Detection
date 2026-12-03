#!/usr/bin/env python3
"""LLM-only pipeline: abbreviation candidates go straight to the LLM, with no
Schwartz-Hearst long-form matching.

    python main_llm_only.py papers/ [--model qwen3.5:4b] [--debug]

Candidates are the scanner terms (seen at least --min-count times) plus, unless
--no-bracketed, any valid short form written inside brackets. Every candidate is
sent to the LLM without a proposed long form; only accepted answers are output.

Written to outputs/<input name>/<model>_llm_only.csv (or _llm_only_debug.csv), next
to main.py's runs, so evaluate.py scores both together:

    python evaluate.py outputs/papers
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import regex as re

from bioc_input import load_documents
from find_abbreviations import PAREN, _valid_short_form, match_rule, tokenise
from main import (DEBUG_HEADER, OUTPUT_ROOT, SIMPLE_HEADER, contexts_for, log,
                  output_dir_for, run_llm, safe_name)
from ollama_resolver import DEFAULT_MODEL, ResolveRequest


def find_candidates(text, min_count=2, bracketed=True):
    """Rows {term, count, rule} for every candidate, most frequent first."""
    counts = Counter(tokenise(text))
    rows = {term: {"term": term, "count": n, "rule": rule}
            for term, n in counts.most_common()
            if n >= min_count and (rule := match_rule(term))}
    if bracketed:
        for m in PAREN.finditer(text):
            sf = re.split(r"[;,]\s", m.group(1).strip())[0].strip()
            if sf not in rows and len(sf.split()) <= 2 and _valid_short_form(sf):
                rows[sf] = {"term": sf, "count": counts.get(sf, 1),
                            "rule": match_rule(sf) or "bracketed"}
    return list(rows.values())


def build_requests(docs, min_count, bracketed):
    rows_by_doc, reqs = {}, []
    for n, doc in enumerate(docs, 1):
        rows = rows_by_doc[doc.doc_id] = find_candidates(doc.text, min_count, bracketed)
        reqs += [ResolveRequest(doc_id=doc.doc_id, abbreviation=r["term"],
                                contexts=contexts_for(r["term"], doc.text), tier=3)
                 for r in rows]
        log(f"  [{n}/{len(docs)}] {doc.doc_id}: {len(rows)} candidates")
    return rows_by_doc, reqs


def output_rows(docs, rows_by_doc, llm, debug):
    for doc in docs:
        for r in rows_by_doc[doc.doc_id]:
            res = llm.get((doc.doc_id, r["term"]))
            if debug:
                # Same columns as main.py --debug (rule fields empty) so evaluate.py
                # reads it; its "rules only" score is then zero by construction.
                raw = (json.dumps(res.raw, ensure_ascii=False) if res.raw else res.error or "") if res else ""
                yield [doc.identifier, r["term"], r["count"], r["rule"], "none", "", "",
                       res.status if res else "", (res.expansion or "") if res else "", raw]
            elif res and res.status == "accepted":
                yield [doc.identifier, r["term"], res.expansion]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a .txt / BioC .xml / BioC .json file, or a folder of them")
    p.add_argument("--output-root", default=OUTPUT_ROOT,
                   help="results go in <output-root>/<input name>/ (default: %(default)s)")
    p.add_argument("-o", "--output", help="file name inside that folder "
                                          "(default: <model>_llm_only.csv)")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--concurrency", type=int, default=4,
                   help="parallel LLM calls; keep equal to OLLAMA_NUM_PARALLEL")
    p.add_argument("--min-count", type=int, default=2,
                   help="minimum occurrences for a scanner candidate (default: %(default)s)")
    p.add_argument("--no-bracketed", dest="bracketed", action="store_false",
                   help="scanner candidates only; skip short forms found in brackets")
    p.add_argument("--debug", action="store_true",
                   help="write every candidate with its LLM details")
    a = p.parse_args(argv)

    try:
        docs = load_documents(a.input, recursive=a.recursive)
    except FileNotFoundError:
        p.error(f"no such file or folder: {a.input}")
    if not docs:
        log("no documents found")
        return 1

    log(f"stage 1: candidates in {len(docs)} document(s)")
    rows_by_doc, reqs = build_requests(docs, a.min_count, a.bracketed)
    log(f"stage 2: {len(reqs)} request(s) to {a.model}")
    llm = run_llm(reqs, a.model, a.host, a.concurrency)

    out_dir = output_dir_for(a.input, a.output_root)
    name = Path(a.output).name if a.output else \
        f"{safe_name(a.model)}_llm_only{'_debug' if a.debug else ''}.csv"
    path = out_dir / name
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(DEBUG_HEADER if a.debug else SIMPLE_HEADER)
        w.writerows(output_rows(docs, rows_by_doc, llm, a.debug))
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
