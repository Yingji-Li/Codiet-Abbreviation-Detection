#!/usr/bin/env python3
"""Auto-CORPus baseline: run abbreviation.py (unchanged) over the same inputs
as main.py and write the same CSV (identifier, abbreviation, long_form).

    python abbreviation_main.py papers/ -o autocorpus.csv
"""
import argparse
import csv
import sys

from bs4 import BeautifulSoup

from abbreviation import get_abbreviations
from bioc_input import PASSAGE_SEP, load_documents


def rows(docs):
    for doc in docs:
        main_text = {"paragraphs": [{"body": p} for p in doc.text.split(PASSAGE_SEP) if p.strip()]}
        bioc = get_abbreviations(main_text, BeautifulSoup("", "html.parser"), doc.source)
        for d in bioc["documents"]:
            for p in d["passages"]:
                if "text_long_1" in p:
                    yield [doc.identifier, p["text_short"], p["text_long_1"]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a .txt / BioC .xml / BioC .json file, or a folder of them")
    p.add_argument("-o", "--output", help="CSV path (default: stdout)")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    a = p.parse_args(argv)

    try:
        docs = load_documents(a.input, recursive=a.recursive)
    except FileNotFoundError:
        p.error(f"no such file or folder: {a.input}")

    if a.output:
        fh = open(a.output, "w", encoding="utf-8", newline="")
    else:
        fh = sys.stdout
        fh.reconfigure(encoding="utf-8")
    try:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("identifier", "abbreviation", "long_form"))
        w.writerows(rows(docs))
    finally:
        if a.output:
            fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
