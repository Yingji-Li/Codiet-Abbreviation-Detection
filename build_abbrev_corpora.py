#!/usr/bin/env python3
"""Turn the ALICE, Ab3P, BIOADI and MEDSTRACT abbreviation corpora into one test set.

    python build_abbrev_corpora.py [--src ~/Downloads/abbreviation_corpora]

Writes, next to this script:
  abbrev_corpora_bioc/<PMID>_bioc.json   one BioC JSON file per abstract, laid out like
                                          the Auto-CORPus files in bioc_test_papers/
  abbrev_corpora_answer_key.csv           every gold pair, one row per (paper, abbreviation),
                                          same columns as bioc_test_papers_answer_key.csv
                                          plus a Dataset column. Several long forms for one
                                          abbreviation in one paper are joined with " | ".
"""
import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "abbrev_corpora_bioc"
KEY_PATH = HERE / "abbrev_corpora_answer_key.csv"

TITLE = {"section_title_1": "document title", "iao_name_1": "document title",
         "iao_id_1": "IAO:0000305"}
ABSTRACT = {"section_title_1": "Abstract", "iao_name_1": "textual abstract section",
            "iao_id_1": "IAO:0000315"}

BIOC_SOURCES = [
    ("Ab3P", "Ab3P/Ab3P_bioc_gold.xml"),
    ("BIOADI", "BIOADI/bioadi_bioc_gold.xml"),
    ("MEDSTRACT", "MEDSTRACT/medstract_bioc_gold.xml"),
]


def norm(s):
    s = s.replace("‐", "-").replace("‑", "-").replace("–", "-")
    return " ".join(s.split()).casefold()


# --- readers ---------------------------------------------------------------

def read_bioc_gold(path):
    """{pmid: (passages [(kind, text)], [(sf, lf)])} from a BioC XML gold file."""
    out = {}
    for d in ET.parse(path).getroot().findall("document"):
        pmid = d.findtext("id").strip()
        passages, pairs = [], []
        for p in d.findall("passage"):
            kind = p.findtext("infon[@key='type']") or "abstract"
            passages.append((kind, p.findtext("text") or ""))
            anns = {a.get("id"): (a.findtext("text") or "").strip() for a in p.findall("annotation")}
            for r in p.findall("relation"):
                roles = {n.get("role"): anns.get(n.get("refid"), "") for n in r.findall("node")}
                if roles.get("ShortForm") and roles.get("LongForm"):
                    pairs.append((roles["ShortForm"], roles["LongForm"]))
        out[pmid] = (passages, pairs)
    return out


def read_medline(path):
    """{pmid: {'TI','AB','JT','DP'}} from a MEDLINE-format text dump."""
    recs, cur, field = {}, None, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("PMID- "):
            cur = {}
            recs[line[6:].strip()] = cur
            field = None
        elif cur is None:
            continue
        elif re.match(r"^[A-Z]{2,4} *- ", line):
            field, val = line[:4].strip(), line[6:]
            cur[field] = (cur[field] + " " + val) if field in cur and field in ("TI", "AB") else cur.get(field, val)
        elif line.startswith("      ") and field:
            cur[field] = cur.get(field, "") + " " + line.strip()
    return {k: {f: " ".join(v.split()) for f, v in r.items()} for k, r in recs.items()}


def read_alice(src):
    """(pmid order list, [(sf, lf)] in file order, medline records)."""
    d = src / "ALICE"
    pmids = [l.strip() for l in (d / "our_E_PMID_list.txt").read_text().splitlines() if l.strip()]
    pairs = []
    for line in (d / "OUR_E_correct.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if "\t" in line:
            sf, lf = line.split("\t", 1)
            if sf.strip() and lf.strip():
                pairs.append((sf.strip(), lf.strip()))
    return pmids, pairs, read_medline(d / "ALICE_abstracts_pubmed.txt")


def assign_alice(pmids, pairs, texts, window=40):
    """ALICE lists its pairs in PMID order without saying which paper each came from.
    Walk both lists together: a pair goes to the next paper (within `window`) whose
    text holds the short and long form, else the short form alone."""
    out, unassigned, i = [], [], 0
    for sf, lf in pairs:
        hit = None
        for test in (lambda t: norm(sf) in t and norm(lf) in t, lambda t: norm(sf) in t):
            for j in range(i, min(i + window, len(pmids))):
                if test(texts.get(pmids[j], "")):
                    hit = j
                    break
            if hit is not None:
                break
        if hit is None:
            unassigned.append((sf, lf))
        else:
            i = hit
            out.append((pmids[hit], sf, lf))
    return out, unassigned


# --- writers ---------------------------------------------------------------

def bioc_json(pmid, datasets, passages, meta):
    infons = {"pmid": pmid, "link": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
              "dataset": ";".join(datasets)}
    infons.update({k: v for k, v in meta.items() if v})
    out, offset = [], 0
    for kind, text in passages:
        text = " ".join(text.split())
        if not text:
            continue
        out.append({"offset": offset, "infons": dict(TITLE if kind == "title" else ABSTRACT),
                    "text": text, "sentences": [], "annotations": [], "relations": []})
        offset += len(text) + 1
    return {"source": f"{' + '.join(datasets)} abbreviation corpus",
            "date": date.today().strftime("%Y%m%d"), "key": KEY_PATH.name,
            "infons": infons,
            "documents": [{"id": pmid, "infons": {}, "passages": out, "relations": []}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path.home() / "Downloads" / "abbreviation_corpora")
    a = ap.parse_args()

    docs = {}                                   # pmid -> {datasets, passages, meta}
    # Every gold pair was annotated as defined in its abstract, so "Full present" is TRUE
    # even when the annotated long form is not verbatim (e.g. Ab3P "congenital DM" for CDM).
    key = defaultdict(lambda: {"lfs": [], "datasets": []})

    def add_pair(pmid, ds, sf, lf, text=None):
        k = key[(pmid, sf)]
        if norm(lf) not in {norm(x) for x in k["lfs"]}:
            k["lfs"].append(" ".join(lf.split()))
        if ds not in k["datasets"]:
            k["datasets"].append(ds)

    for ds, rel in BIOC_SOURCES:
        for pmid, (passages, pairs) in read_bioc_gold(a.src / rel).items():
            docs.setdefault(pmid, {"datasets": [], "passages": passages, "meta": {}})["datasets"].append(ds)
            for sf, lf in pairs:
                add_pair(pmid, ds, sf, lf)

    pmids, pairs, medline = read_alice(a.src)
    alice_text = {p: norm(f"{r.get('TI', '')} {r.get('AB', '')}") for p, r in medline.items()}
    assigned, unassigned = assign_alice(pmids, pairs, alice_text)
    for pmid in dict.fromkeys(pmids):
        r = medline.get(pmid)
        if not r:
            continue
        if pmid in docs:                        # already have this paper from another corpus
            docs[pmid]["datasets"].append("ALICE")
            continue
        year = (r.get("DP") or "")[:4]
        docs[pmid] = {"datasets": ["ALICE"],
                      "passages": [("title", r.get("TI", "")), ("abstract", r.get("AB", ""))],
                      "meta": {"journal": r.get("JT", ""), "year": year if year.isdigit() else ""}}
    for pmid, sf, lf in assigned:
        add_pair(pmid, "ALICE", sf, lf)

    OUT_DIR.mkdir(exist_ok=True)
    for pmid, d in docs.items():
        (OUT_DIR / f"{pmid}_bioc.json").write_text(
            json.dumps(bioc_json(pmid, d["datasets"], d["passages"], d["meta"]),
                       indent=2, ensure_ascii=False), encoding="utf-8")

    order = {p: i for i, p in enumerate(docs)}
    with open(KEY_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PMCID", "Abbreviation", "Full", "Full present", "Dataset"])
        for (pmid, sf), k in sorted(key.items(), key=lambda kv: (order.get(kv[0][0], 1e9), kv[0][1])):
            w.writerow([pmid, sf, " | ".join(k["lfs"]), "TRUE", ";".join(k["datasets"])])

    print(f"{len(docs)} abstracts -> {OUT_DIR}")
    print(f"{len(key)} key rows -> {KEY_PATH}")
    print(f"ALICE: {len(assigned)}/{len(pairs)} pairs matched to a paper; unmatched: {unassigned}")


if __name__ == "__main__":
    main()
