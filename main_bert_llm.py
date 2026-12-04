#!/usr/bin/env python3
"""BioLinkBERT + LLM pipeline: BioLinkBERT replaces the rules as stage 1, and the
pairs it is unsure of go to the same LLM stage main.py uses.

    python biolinkbert_baseline.py predict abbrev_corpora_bioc    # writes the TSV below
    python main_bert_llm.py abbrev_corpora_bioc [--model qwen3.5:4b] [--threshold 0.9]
    python evaluate.py outputs/abbrev_corpora_bioc

Stage 1 reads outputs/<input name>/<bert>_confidence.tsv and, by default
(--routing rules), also runs the rule stage (find_abbreviations.py) on each document:
  kept    BERT >= --threshold and the rules give the same long form    no LLM
  tier 2  BERT below --threshold                                       LLM checks the
          BERT and the rules give different long forms                 proposed long
            (both are shown; the rules' first if its initials match)   form; kept if
          only BERT or only the rules give a long form                 the LLM can't
                                                                       decide
  tier 3  neither gives a long form, but BERT tagged it as a short     LLM looks for a
          form (skip with --no-unpaired)                               definition;
                                                                       dropped unless
                                                                       it finds one
Terms only the rules' scanner found, with no long form from either system, are not
sent: on abbrev_corpora_bioc they were 3,879 of 5,351 requests, and qwen3.8:27b turned
them into 29 correct and 436 wrong pairs (F1 0.882 -> 0.842). --scanner sends them.
Written to outputs/<input name>/<bert>_rules_<model>.csv (or _debug.csv), with
"_scanner" after "rules" when --scanner is on.

--routing confidence is the earlier pipeline, BERT's confidence alone:
  tier 1  pair with confidence >= --threshold        kept as BERT gave it, no LLM
  tier 2  pair below --threshold                     LLM checks BERT's long form;
                                                     kept if the LLM can't decide
  tier 3  short form BERT found but could not pair   LLM looks for a definition;
          (skip with --no-unpaired)                  dropped unless the LLM finds one
Written to outputs/<input name>/<bert>_<model>.csv.

Stage 2 and the output are main.py's, so --debug, --ensemble and the rest behave the
same. --dry-run prints the routing counts without calling the LLM.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from bioc_input import load_documents
from find_abbreviations import find_long_forms
from main import (CONTEXT_CHARS, OUTPUT_ROOT, contexts_for, log, output_dir_for, run_llm,
                  safe_name, write_output)
from ollama_resolver import DEFAULT_MODEL, ResolveRequest

DEFAULT_THRESHOLD = 0.9


def read_confidences(path):
    """{identifier: [row dict]} from biolinkbert_baseline.py's _confidence.tsv."""
    by_id = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            r["confidence"] = float(r["confidence"])
            by_id.setdefault(r["identifier"], []).append(r)
    return by_id


def tier_rows(doc, preds, threshold, unpaired=True):
    """main.py-style rule rows {term, count, rule, status, long_form, reason} where
    status is exact (tier 1), flag (tier 2) or none (tier 3)."""
    rows = []
    for p in preds:
        term, lf, conf = p["abbreviation"], p["long_form"], p["confidence"]
        if not lf:
            if not unpaired:
                continue
            status, reason = "none", f"bert unpaired short form, sf conf {conf:.3f}"
        else:
            status = "exact" if conf >= threshold else "flag"
            reason = (f"bert conf {conf:.3f} (sf {p['sf_confidence']}, "
                      f"lf {p['lf_confidence']})")
        rows.append({"term": term, "count": doc.text.count(term), "rule": "bert",
                     "status": status, "long_form": lf, "reason": reason})
    return rows


def _same(a, b):
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def route_rows(doc, preds, threshold, unpaired=True, scanner=False):
    """BERT + rules routing: rows {term, count, rule, status, long_form, alternative,
    reason} where status is exact (kept, no LLM), flag (tier 2) or none (tier 3).

      kept    BERT >= threshold and the rules give the same long form
      tier 2  BERT below threshold (with the long form, even if the rules agree)
              BERT and the rules give different long forms (both go to the LLM;
                the rules' one is proposed first when its initials match exactly)
              only one of them gives a long form (that one is proposed)
      tier 3  neither gives a long form, but BERT tagged the term as a short form
              (skip with --no-unpaired) or, with scanner=True, the rules'
              scanner matched it
    A tier 2 term keeps its proposed long form if the LLM can't decide."""
    bert, bert_unpaired = {}, set()
    for p in preds:
        if p["long_form"]:
            bert.setdefault(p["abbreviation"], p)
        else:
            bert_unpaired.add(p["abbreviation"])
    rules = {r["term"]: r for r in find_long_forms(doc.text)}

    rows = []
    for term in dict.fromkeys([*bert, *rules, *bert_unpaired]):
        b, r = bert.get(term), rules.get(term)
        b_lf = b["long_form"] if b else ""
        r_lf = r["long_form"] if r and r["status"] in ("exact", "flag") else ""
        alternative = ""
        if b_lf and r_lf:
            conf = b["confidence"]
            if _same(b_lf, r_lf):
                status, lf, source = ("exact" if conf >= threshold else "flag"), b_lf, "bert+rules"
                reason = f"bert and rules agree, bert conf {conf:.3f}"
            else:
                status, source = "flag", "bert+rules"
                lf, alternative = (r_lf, b_lf) if r["status"] == "exact" else (b_lf, r_lf)
                reason = (f"bert and rules disagree (rules {r['status']}), "
                          f"bert conf {conf:.3f}")
        elif b_lf:
            status, lf, source = "flag", b_lf, "bert"
            reason = f"bert only, rules found no long form, bert conf {b['confidence']:.3f}"
        elif r_lf:
            status, lf, source = "flag", r_lf, "rules"
            reason = f"rules only ({r['status']}: {r['reason'] or 'initials match'})"
        else:
            from_bert = term in bert_unpaired and unpaired
            if not (from_bert or (r and scanner)):
                continue
            status, lf = "none", ""
            source = "bert+rules" if r and term in bert_unpaired else "rules" if r else "bert"
            reason = "no long form; candidate from " + {
                "bert": "bert (unpaired short form)", "rules": f"rules scanner ({r and r['rule']})",
                "bert+rules": "bert and rules scanner"}[source]
        rows.append({"term": term, "count": doc.text.count(term), "rule": source,
                     "status": status, "long_form": lf, "alternative": alternative,
                     "reason": reason + (f"; alternative: {alternative}" if alternative else "")})
    return rows


def build_requests(docs, preds_by_id, threshold, unpaired, context_chars=CONTEXT_CHARS,
                   routing="rules", scanner=False):
    rows_by_doc, reqs = {}, []
    for doc in docs:
        preds = preds_by_id.get(doc.identifier, [])
        rows = rows_by_doc[doc.doc_id] = (
            route_rows(doc, preds, threshold, unpaired, scanner) if routing == "rules"
            else tier_rows(doc, preds, threshold, unpaired))
        reqs += [ResolveRequest(doc_id=doc.doc_id, abbreviation=r["term"],
                                contexts=contexts_for(r["term"], doc.text, context_chars),
                                tier=2 if r["status"] == "flag" else 3,
                                proposed=r["long_form"] or None,
                                alternative=r.get("alternative") or None)
                 for r in rows if r["status"] in ("flag", "none")]
    all_rows = [r for rows in rows_by_doc.values() for r in rows]
    tiers = Counter(r["status"] for r in all_rows)
    log(f"  kept without LLM: {tiers['exact']}, tier 2 (check a long form): "
        f"{tiers['flag']}, tier 3 (find a definition): {tiers['none']}")
    if routing == "rules":
        why = Counter((r["status"], r["rule"], bool(r.get("alternative"))) for r in all_rows)
        for (st, src, alt), n in sorted(why.items()):
            log(f"    {st:5} {src:10}{' (disagree)' if alt else ''}: {n}")
    return rows_by_doc, reqs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="the BioC file or folder BioLinkBERT predicted on")
    p.add_argument("--bert", default="biolinkbert",
                   help="run name used with biolinkbert_baseline.py predict "
                        "(default: %(default)s; 'bert' for the control)")
    p.add_argument("--confidence", help="explicit _confidence.tsv path instead of "
                                        "outputs/<input name>/<bert>_confidence.tsv")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="pairs below this confidence go to the LLM (default: %(default)s)")
    p.add_argument("--no-unpaired", dest="unpaired", action="store_false",
                   help="don't send BERT's unpaired short forms to the LLM (tier 3)")
    p.add_argument("--routing", choices=("rules", "confidence"), default="rules",
                   help="rules: BERT is checked against find_abbreviations.py (default); "
                        "confidence: BERT's confidence alone decides, as before")
    p.add_argument("--scanner", action="store_true",
                   help="with --routing rules, also send terms only the rules' scanner "
                        "found, with no long form (tier 3; off by default, see above)")
    p.add_argument("--dry-run", action="store_true",
                   help="route only: print the tier counts, send nothing to the LLM")
    p.add_argument("--output-root", default=OUTPUT_ROOT,
                   help="results go in <output-root>/<input name>/ (default: %(default)s)")
    p.add_argument("-o", "--output", help="file name inside that folder "
                                          "(default: <bert>_<model>.csv)")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--concurrency", type=int, default=4,
                   help="parallel LLM calls; keep equal to OLLAMA_NUM_PARALLEL")
    p.add_argument("--debug", action="store_true",
                   help="write every term with its BERT and LLM details")
    p.add_argument("--context-chars", type=int, default=CONTEXT_CHARS)
    e = p.add_argument_group("ensemble (as in main.py)")
    e.add_argument("--ensemble", type=int, default=1, metavar="N")
    e.add_argument("--temperature", type=float, default=None)
    e.add_argument("--min-votes", type=int, default=None)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--no-judge", dest="judge", action="store_false")
    a = p.parse_args(argv)

    try:
        docs = load_documents(a.input, recursive=a.recursive)
    except FileNotFoundError:
        p.error(f"no such file or folder: {a.input}")
    if not docs:
        log("no documents found")
        return 1
    out_dir = output_dir_for(a.input, a.output_root)
    conf_path = Path(a.confidence) if a.confidence else out_dir / f"{a.bert}_confidence.tsv"
    if not conf_path.is_file():
        p.error(f"{conf_path} not found; run first:\n  python biolinkbert_baseline.py "
                f"predict {a.input}" + (f" --model {a.bert}" if a.bert != "biolinkbert" else ""))

    preds = read_confidences(conf_path)
    unknown = set(preds) - {d.identifier for d in docs}
    if unknown:
        log(f"  WARNING: {len(unknown)} identifiers in {conf_path.name} match no document "
            f"(e.g. {sorted(unknown)[0]}); was it predicted on a different input?")

    log(f"stage 1: {a.bert} predictions from {conf_path.name}, threshold {a.threshold}, "
        f"routing by {a.routing}")
    rows_by_doc, reqs = build_requests(docs, preds, a.threshold, a.unpaired, a.context_chars,
                                       a.routing, a.scanner)
    if a.dry_run:
        log(f"dry run: {len(reqs)} request(s) would go to {a.model}")
        return 0
    log(f"stage 2: {len(reqs)} request(s) to {a.model}")
    llm = run_llm(reqs, a.model, a.host, a.concurrency, ensemble=a.ensemble,
                  temperature=a.temperature, min_votes=a.min_votes, seed=a.seed,
                  judge=a.judge)

    route = ("_rules" + ("_scanner" if a.scanner else "")) if a.routing == "rules" else ""
    stem = f"{a.bert}{route}_{safe_name(a.model)}"
    if a.ensemble > 1:
        t = 0.7 if a.temperature is None else a.temperature
        stem += f"_ens{a.ensemble}_t{t:g}{'_judge' if a.judge else ''}"
    name = Path(a.output).name if a.output else f"{stem}{'_debug' if a.debug else ''}.csv"
    write_output(out_dir / name, docs, rows_by_doc, llm, a.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
