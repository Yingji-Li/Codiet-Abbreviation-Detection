#!/usr/bin/env python3
"""
Run the abbreviation pipeline with several Ollama models and score them all.

    python test_models.py bioc_test_papers/ [--models a:4b b:8b] [--debug] [--key KEY.csv]

The rule stage runs once; each model then resolves the same LLM requests. Every
model's CSV goes to outputs/<input name>/<model>.csv (see main.py), and at the end
evaluate.py scores everything in that folder.
"""
import argparse
import sys
import time

from ollama import Client

import evaluate
from bioc_input import load_documents
from main import (OUTPUT_ROOT, log, output_dir_for, run_llm, run_rules, safe_name,
                  write_output)

# Models to test when --models is not given
MODELS = [
    "ifm/k2-horizon:7b",
    "qwen3.5:9b",
    "granite4.2:8b",
    "gpt-oss:20b",
    "gemma4:12b",
    "ministral-3:14b",
    "qwen3.8:27b",
    "muse-glimmer:30b",
    "granite4.2:30b",      
]


def installed_models(host):
    """Tags available on the Ollama host (both 'name' and 'name:latest' forms)."""
    tags = set()
    for m in Client(host=host).list().models:
        tag = m.model
        tags.add(tag)
        if tag.endswith(":latest"):
            tags.add(tag.removesuffix(":latest"))
    return tags


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a .txt / BioC .xml / BioC .json file, or a folder of them")
    p.add_argument("--models", nargs="+", default=MODELS, help="default: MODELS in this file")
    p.add_argument("--output-root", default=OUTPUT_ROOT)
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--concurrency", type=int, default=4,
                   help="parallel LLM calls; keep equal to OLLAMA_NUM_PARALLEL")
    p.add_argument("--debug", action="store_true",
                   help="write every term with rule and LLM details (scored as rules and rules+LLM)")
    p.add_argument("--key", help="answer key for the evaluation (default: chosen from the input name)")
    p.add_argument("--no-eval", action="store_true", help="only write the CSVs")
    a = p.parse_args(argv)

    try:
        available = installed_models(a.host)
    except Exception as e:
        log(f"cannot reach Ollama at {a.host}: {type(e).__name__}: {e}")
        return 1
    models = [m for m in dict.fromkeys(a.models) if m in available]
    for m in a.models:
        if m not in available:
            log(f"skipping {m}: not on {a.host} (run `ollama pull {m}` there first)")
    if not models:
        log("no models to test")
        return 1

    try:
        docs = load_documents(a.input, recursive=a.recursive)
    except FileNotFoundError:
        p.error(f"no such file or folder: {a.input}")
    if not docs:
        log("no documents found")
        return 1

    log(f"stage 1: rules over {len(docs)} document(s)")
    rows_by_doc, reqs = run_rules(docs)
    out_dir = output_dir_for(a.input, a.output_root)
    suffix = "_debug" if a.debug else ""

    for n, model in enumerate(models, 1):
        log(f"\nstage 2 [{n}/{len(models)}]: {len(reqs)} request(s) to {model}")
        t0 = time.perf_counter()
        try:
            llm = run_llm(reqs, model, a.host, a.concurrency)
        except Exception as e:                  # one bad model should not stop the rest
            log(f"  {model} failed: {type(e).__name__}: {e}")
            continue
        log(f"  {model} took {time.perf_counter() - t0:.0f}s")
        write_output(out_dir / f"{safe_name(model)}{suffix}.csv", docs, rows_by_doc, llm, a.debug)

    if a.no_eval:
        return 0
    log(f"\nevaluating {out_dir}")
    return evaluate.main([str(out_dir), *(["--key", a.key] if a.key else [])])


if __name__ == "__main__":
    sys.exit(main())
