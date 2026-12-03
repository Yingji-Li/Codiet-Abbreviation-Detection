#!/usr/bin/env python3
"""Score pipeline CSVs against the answer key.

    python evaluate.py                          # every output folder main.py made
    python evaluate.py outputs/bioc_test_papers  # every CSV in one folder
    python evaluate.py results.csv [more.csv ...] [--key KEY.csv] [--summary]
    python evaluate.py outputs/bioc_test_papers --out report.txt   # also saved, UTF-8
    python evaluate.py outputs/abbrev_corpora_bioc --by-dataset     # per source corpus

A simple CSV (identifier, abbreviation, long_form) is scored as one system.
A --debug CSV is scored twice: rules only, and rules+LLM.
For outputs/<name>/ the key is <name>_answer_key.csv (a trailing _bioc is dropped)
next to this script, else bioc_test_papers_answer_key.csv; --key overrides it.
recall = correct / key TRUE rows; precision = correct / (correct + wrong_lf + hallucinated).
"""
import argparse
import contextlib
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from main import OUTPUT_ROOT, final_long_form

HERE = Path(__file__).resolve().parent
DEFAULT_KEY = HERE / "bioc_test_papers_answer_key.csv"
SHOW_LISTS = True           # per-term lists; off with --summary
BY_DATASET = False         # --by-dataset
DATASETS = None             # {(identifier, abbreviation): {dataset}} with --by-dataset


def demojibake(s):
    """Undo double-encoded UTF-8 ('fÃ¼r' -> 'für')."""
    for enc in ("cp1252", "latin-1"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return s


def norm(s):
    s = demojibake(s)
    for a, b in (("‐", "-"), ("‑", "-"), ("–", "-"), ("’", "'"), ("‘", "'")):
        s = s.replace(a, b)
    return " ".join(s.split()).casefold()


def load_key(path):
    """{(identifier, abbreviation): (long_forms, defined_in_text)}"""
    with open(path, encoding="utf-8") as f:
        return {(r["PMCID"].strip(), r["Abbreviation"].strip()):
                (r["Full"].strip(), r["Full present"].strip().upper() == "TRUE")
                for r in csv.DictReader(f) if r["PMCID"]}


def load_datasets(path):
    """{(identifier, abbreviation): {dataset, ...}} from a key's Dataset column, or None."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "Dataset" not in rows[0]:
        return None
    return {(r["PMCID"].strip(), r["Abbreviation"].strip()):
            set(filter(None, r["Dataset"].strip().split(";"))) for r in rows if r["PMCID"]}


def print_by_dataset(name, pred, key):
    """Score again within each source corpus. A document belongs to a corpus when one
    of its key rows does, so predictions in documents with no key rows are left out."""
    if not DATASETS:
        return
    docs = defaultdict(set)
    for (ident, _), ds in DATASETS.items():
        for d in ds:
            docs[d].add(ident)
    for d in sorted(docs):
        sub_key = {k: v for k, v in key.items() if d in DATASETS.get(k, ())}
        sub_pred = {k: v for k, v in pred.items() if k[0] in docs[d]}
        print_score(f"{name}/{d}"[:22], *score(sub_pred, sub_key))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(pred, key):
    out = defaultdict(list)
    for k, lf in pred.items():
        if k not in key:
            out["unkeyed"].append((k, lf))
        elif not key[k][1]:
            out["hallucinated"].append((k, lf))
        elif norm(lf) in {norm(alt) for alt in key[k][0].split(" | ")}:
            out["correct"].append((k, lf))
        else:
            out["wrong_lf"].append((k, lf))
    n_true = sum(1 for _, present in key.values() if present)
    c = len(out["correct"])
    scored = c + len(out["wrong_lf"]) + len(out["hallucinated"])
    return out, {"n_true": n_true, "recall": c / n_true if n_true else 0.0,
                 "precision": c / scored if scored else 0.0}


def print_score(name, s, m):
    print(f"  {name:10} correct {len(s['correct']):3}/{m['n_true']}  "
          f"wrong_lf {len(s['wrong_lf']):2}  hallucinated {len(s['hallucinated']):2}  "
          f"unkeyed {len(s['unkeyed']):2}  | recall {m['recall']:.3f}  "
          f"precision {m['precision']:.3f}")


def print_lists(lines):
    if not SHOW_LISTS:
        return
    for label, items in lines:
        if items:
            print(f"  {label}: " + "; ".join(sorted(items)))


def report_simple(path, rows, key):
    pred = {}
    for r in rows:
        if r["long_form"]:
            pred.setdefault((r["identifier"], demojibake(r["abbreviation"])), r["long_form"])
    s, m = score(pred, key)
    print(f"\n=== {path}")
    print_score("simple", s, m)
    print_by_dataset("simple", pred, key)
    ok = {k for k, _ in s["correct"]}
    print_lists([
        ("wrong long form", [f"{k[1]}={lf!r} (key {key[k][0]!r})" for k, lf in s["wrong_lf"]]),
        ("hallucinated", [f"{k[1]}={lf!r}" for k, lf in s["hallucinated"]]),
        ("unkeyed", [f"{k[1]}={lf!r}" for k, lf in s["unkeyed"]]),
        ("missed", [k[1] for k, (_, present) in key.items() if present and k not in ok]),
    ])
    return [(Path(path).name, s, m)]


def report_debug(path, rows, key):
    rules, llm = {}, {}
    for r in rows:
        k = (r["identifier"], demojibake(r["term"]))
        if r["status"] in ("exact", "flag"):
            rules[k] = r["long_form"]
        res = (SimpleNamespace(status=r["llm_status"], expansion=r["llm_expansion"])
               if r["llm_status"] else None)
        if lf := final_long_form(r, res):
            llm[k] = lf
    (sr, mr), (sl, ml) = score(rules, key), score(llm, key)
    print(f"\n=== {path}")
    print(f"LLM statuses: {dict(Counter(r['llm_status'] for r in rows if r['llm_status']))}")
    print_score("rules", sr, mr)
    print_score("rules+LLM", sl, ml)
    print_by_dataset("rules", rules, key)
    print_by_dataset("rules+LLM", llm, key)
    ok_rules = {k for k, _ in sr["correct"]}
    ok_llm = {k for k, _ in sl["correct"]}
    print_lists([
        ("gained by LLM", [f"{k[1]}={llm[k]!r}" for k in ok_llm - ok_rules]),
        ("lost by LLM", [f"{k[1]} (rules {rules.get(k)!r}, LLM {llm.get(k)!r})"
                         for k in ok_rules - ok_llm]),
        ("wrong long form", [f"{k[1]}={lf!r} (key {key[k][0]!r})" for k, lf in sl["wrong_lf"]]),
        ("hallucinated", [f"{k[1]}={lf!r}" for k, lf in sl["hallucinated"]]),
        ("unkeyed, from the LLM", [f"{k[1]}={lf!r}" for k, lf in sl["unkeyed"] if k not in rules]),
        ("still missed", [k[1] for k, (_, present) in key.items() if present and k not in ok_llm]),
        ("rejected_not_in_text", [f"{r['term']}={r['llm_expansion']!r}" for r in rows
                                  if r["llm_status"] == "rejected_not_in_text"]),
        ("rejected_no_evidence", [f"{r['term']}={r['llm_expansion']!r}" for r in rows
                                  if r["llm_status"] == "rejected_no_evidence"]),
        ("errors", [f"{r['term']}: {r['llm_raw'][:100]}" for r in rows
                    if r["llm_status"] == "error"][:5]),
    ])
    name = Path(path).name
    return [(f"{name} [rules]", sr, mr), (f"{name} [rules+LLM]", sl, ml)]


def key_for(folder):
    """The answer key matching an outputs/<name>/ folder."""
    name = Path(folder).name
    for stem in (name, name.removesuffix("_bioc")):
        if (path := HERE / f"{stem}_answer_key.csv").is_file():
            return path
    return DEFAULT_KEY


def collect(targets, key_override):
    """[(key path, [csv paths])], one group per folder (or per loose-file key)."""
    groups = {}
    for t in map(Path, targets):
        if t.is_dir():
            csvs = sorted(t.rglob("*.csv"))
            if not csvs:
                print(f"warning: no CSVs in {t}", file=sys.stderr)
            for c in csvs:
                groups.setdefault(key_override or key_for(c.parent), []).append(c)
        elif t.is_file():
            groups.setdefault(key_override or key_for(t.parent), []).append(t)
        else:
            print(f"warning: no such file or folder: {t}", file=sys.stderr)
    return list(groups.items())


def print_table(results):
    width = max(len(label) for label, _, _ in results)
    print(f"\n{'system':{width}}  correct    wrong_lf  halluc.  recall  precision")
    for label, s, m in sorted(results, key=lambda r: -r[2]["recall"]):
        print(f"{label:{width}}  {len(s['correct']):5}/{m['n_true']:<5} {len(s['wrong_lf']):6}  "
              f"{len(s['hallucinated']):7}  {m['recall']:6.3f}  {m['precision']:9.3f}")


class Tee:
    """Write to several streams at once (the terminal and the --out file)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main(argv=None):
    global SHOW_LISTS, BY_DATASET
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="*",
                   help=f"CSV(s) or folders of them (default: every folder in {OUTPUT_ROOT})")
    p.add_argument("--key", help="one answer key for everything (default: chosen per folder)")
    p.add_argument("--summary", action="store_true", help="scores only, no per-term lists")
    p.add_argument("--out", help="also write the report to this file (UTF-8)")
    p.add_argument("--by-dataset", action="store_true",
                   help="also score each source corpus (needs a Dataset column in the key)")
    a = p.parse_args(argv)
    SHOW_LISTS = not a.summary
    BY_DATASET = a.by_dataset

    sys.stdout.reconfigure(encoding="utf-8")
    if not a.out:
        return run(a)
    with open(a.out, "w", encoding="utf-8") as fh,             contextlib.redirect_stdout(Tee(sys.stdout, fh)):
        code = run(a)
    print(f"report written to {a.out}", file=sys.stderr)
    return code


def run(a):
    global DATASETS
    targets = a.results or sorted(d for d in Path(OUTPUT_ROOT).glob("*") if d.is_dir())
    groups = collect(targets, a.key)
    if not groups:
        print("nothing to evaluate", file=sys.stderr)
        return 1

    for key_path, paths in groups:
        key = load_key(key_path)
        DATASETS = load_datasets(key_path) if BY_DATASET else None
        print(f"\n##### key: {Path(key_path).name}  ({len(paths)} output(s))")
        results = []
        for path in paths:
            rows = read_csv(path)
            debug = bool(rows) and "llm_status" in rows[0]
            results += (report_debug if debug else report_simple)(path, rows, key)
        if len(results) > 1:
            print_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
