#!/usr/bin/env python3
"""BioLinkBERT baseline: train on the Schwartz & Hearst corpus, predict on any BioC folder.

    python biolinkbert_baseline.py train          # or ./train_biolinkbert.sh
    python biolinkbert_baseline.py predict abbrev_corpora_bioc
    python evaluate.py outputs/abbrev_corpora_bioc --by-dataset

General-domain control (same recipe, bert-base-uncased instead; or ./train_bert.sh):
    python biolinkbert_baseline.py download-base --model bert   # once, to models/
    python biolinkbert_baseline.py train --model bert           # -> models/bert_sh
    python biolinkbert_baseline.py predict abbrev_corpora_bioc --model bert   # -> bert.csv
evaluate.py then scores biolinkbert.csv and bert.csv side by side.

The task is token classification (BIO tags for short forms and long forms). Predicted
spans are paired afterwards: each short form takes the nearest long form beside it.

Training data (--train, may be repeated):
  *.txt   the original S&H "yeast" file, yeast_abbrev_labeled.txt from
          https://biotext.berkeley.edu/data.html (1000 abstracts, 954 pairs, tagged
          inline as <Long id=N>..</Long> and <Short id=N>..</Short>)
  *.xml   a BioC gold file with ShortForm/LongForm annotations, e.g. the re-annotated
          SH-BioC.zip from http://bioc.sourceforge.net, or the Ab3P/BIOADI/MEDSTRACT gold
Defaults: training data data/yeast/yeast_abbrev_labeled.txt, base weights
models/BioLinkBERT-base (falls back to the Hub copy if that folder is missing).
Every test set in this folder (abbrev_corpora_bioc, bioc_test_papers and their answer
keys) is always excluded from training, by PMID and by shared sentences; --exclude
adds more.

predict writes outputs/<input name>/<run name>.csv (identifier, abbreviation, long_form),
the same layout main.py uses, so evaluate.py picks the matching answer key. Beside it,
<run name>_confidence.tsv holds the same rows plus the model's confidence in each pair:
the lower of its short form's and long form's span confidence, where a span's
confidence is the smallest probability of the chosen tag over its tokens. Short forms
the model found but could not pair are listed there too, with an empty long form.
main_bert_llm.py sends the uncertain rows to the LLM (tier 2 / tier 3).

Needs: pip install -r requirements-biolinkbert.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / "outputs"

# --model presets. Both are 12-layer, 768-wide, uncased BERT-base encoders, so the only
# difference between them is the pretraining corpus (PubMed + citation links vs.
# Wikipedia + BooksCorpus): the "bert" run is the control for the "biolinkbert" run.
MODELS = {
    "biolinkbert": {"hub": "michiyasunaga/BioLinkBERT-base",
                    "local": HERE / "models" / "BioLinkBERT-base",   # committed, sharded
                    "model_dir": HERE / "models" / "biolinkbert_sh",
                    "name": "biolinkbert"},
    "bert":        {"hub": "google-bert/bert-base-uncased",
                    "local": HERE / "models" / "bert-base-uncased",  # see download-base
                    "model_dir": HERE / "models" / "bert_sh",
                    "name": "bert"},
}
DEFAULT_MODEL = "biolinkbert"


def base_for(preset):
    """Local copy of the preset's base weights if present, else its Hub id."""
    m = MODELS[preset]
    return str(m["local"]) if (m["local"] / "config.json").exists() else m["hub"]


DEFAULT_TRAIN = [HERE / "data" / "yeast" / "yeast_abbrev_labeled.txt"]
# Every test set in this folder. Training abstracts in any of them are always dropped,
# by PMID and by shared sentences (some test files are not named by PMID).
TEST_SETS = [p for p in (HERE / "abbrev_corpora_bioc", HERE / "abbrev_corpora_answer_key.csv",
                         HERE / "bioc_test_papers", HERE / "bioc_test_papers_answer_key.csv")
             if p.exists()]

LABELS = ["O", "B-SF", "I-SF", "B-LF", "I-LF"]
L2I = {l: i for i, l in enumerate(LABELS)}
MAX_PAIR_GAP = 40          # chars allowed between a short form and its long form
EDGE_PUNCT = " \t\n,;:.([{)]}\"'"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


@dataclass
class Example:
    doc_id: str                         # PMID where known
    text: str
    spans: list = field(default_factory=list)   # [(start, end, "SF" | "LF")]
    pairs: list = field(default_factory=list)   # [(sf, lf)] gold, for dev scoring


# --- training data readers ---------------------------------------------------

TAG = re.compile(r"<(/?)(Long|Short)(?: id=(\d+))?>")
PMID_LINE = re.compile(r"^PMID:\s*(\d+).*$", re.M)
# Repairs for the broken tags in yeast_abbrev_labeled.txt, applied before parsing.
TAG_REPAIRS = [
    (re.compile(r"<(/?)(long|short)\b"), lambda m: f"<{m[1]}{m[2].title()}"),  # <long id=41>
    (re.compile(r"<(Long|Short) id-(\d+)>"), r"<\1 id=\2>"),                  # <Short id-33>
    (re.compile(r"\(</Short id=(\d+)>"), r"(<Short id=\1>"),                  # (</Short id=111>hPCNA
    (re.compile(r"(\w)<Short>\)"), r"\1</Short>)"),                          # END<Short>)
    (re.compile(r"</Short(?=[)\s])"), "</Short>"),                            # NF2</Short)
    (re.compile(r"\(Short id=(\d+)>"), r"(<Short id=\1>"),                    # (Short id=314>eIF3
]


def read_sh_yeast(path):
    """Examples from the BioText yeast_abbrev_labeled.txt file.

    Each record ends with a 'PMID: n [...]' line. Broken tags are repaired first, line
    breaks folded to spaces, then tags stripped while their spans are kept. Open tags
    sit on a stack, so nested and interleaved long forms close the right tag.
    Pairs: Long and Short with the same id inside the record; ids are reused (even
    within one record) or missing, so those fall back to the nearest opposite span.
    Records whose tags still don't parse, or whose long forms overlap (discontinuous
    forms such as 'enhanced cyan and yellow fluorescent proteins (ECFP, EYFP)') are
    dropped: their BIO labels would be wrong."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    for pat, rep in TAG_REPAIRS:
        raw = pat.sub(rep, raw)
    examples, dropped, start = [], [], 0
    for m in PMID_LINE.finditer(raw):
        record, pmid, start = raw[start:m.start()], m.group(1), m.end()
        record = " ".join(re.sub(r"^\s*\d+:\s+", "", record.strip()).split())
        out, spans, stack, pos, n, bad = [], [], [], 0, 0, False
        for t in TAG.finditer(record):
            out.append(record[pos:t.start()])
            n += t.start() - pos
            pos = t.end()
            closing, kind, tid = t.group(1) == "/", t.group(2), t.group(3)
            if not closing:
                stack.append((kind, tid, n))
                continue
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == kind:
                    _, oid, s = stack.pop(k)
                    spans.append((s, n, "SF" if kind == "Short" else "LF", oid))
                    break
            else:
                bad = True                                  # stray closing tag
        out.append(record[pos:])
        text = "".join(out)
        spans = sorted((*_trim(text, s, e, l), i) for s, e, l, i in spans)
        spans = [sp for sp in spans if sp[1] > sp[0]]
        overlap = any(a[1] > b[0] for a, b in zip(spans, spans[1:]))
        if bad or stack or overlap or "<" in text and re.search(r"</?(Long|Short)", text):
            dropped.append(pmid)
            continue
        examples.append(Example(pmid, text, [sp[:3] for sp in spans], _pair_by_id(text, spans)))
    if dropped:
        log(f"{Path(path).name}: dropped {len(dropped)} records with unusable tags: "
            f"{', '.join(dropped)}")
    return examples


def _pair_by_id(text, spans):
    by_id = {}
    for sp in spans:
        by_id.setdefault(sp[3], {"SF": [], "LF": []})[sp[2]].append(sp)
    pairs, rest = [], []
    for tid, d in by_id.items():
        if tid is not None and len(d["SF"]) == 1 and len(d["LF"]) == 1:
            pairs.append((d["SF"][0], d["LF"][0]))
        else:
            rest += d["SF"] + d["LF"]
    lfs = [sp for sp in rest if sp[2] == "LF"]
    for sf in (sp for sp in rest if sp[2] == "SF"):
        best = min(lfs, key=lambda l: abs(l[0] - sf[0]), default=None)
        if best:
            lfs.remove(best)
            pairs.append((sf, best))
    return [(text[s[0]:s[1]], text[l[0]:l[1]]) for s, l in pairs]


def read_bioc_gold(path):
    """Examples from a BioC XML gold file (one per document, passages joined)."""
    examples = []
    for d in ET.parse(path).getroot().findall("document"):
        pmid = (d.findtext("id") or "").strip()
        parts, spans, pairs, base = [], [], [], 0
        for p in d.findall("passage"):
            ptext = p.findtext("text") or ""
            poff = int(p.findtext("offset") or 0)
            anns = {}
            for a in p.findall("annotation"):
                role = a.findtext("infon[@key='ABBR']") or ""
                loc = a.find("location")
                if loc is None or role not in ("ShortForm", "LongForm"):
                    continue
                s = int(loc.get("offset")) - poff
                e = s + int(loc.get("length"))
                label = "SF" if role == "ShortForm" else "LF"
                spans.append((base + s, base + e, label))
                anns[a.get("id")] = ptext[s:e]
            for r in p.findall("relation"):
                roles = {n.get("role"): anns.get(n.get("refid"), "") for n in r.findall("node")}
                if roles.get("ShortForm") and roles.get("LongForm"):
                    pairs.append((roles["ShortForm"], roles["LongForm"]))
            parts.append(ptext)
            base += len(ptext) + 2
        text = "\n\n".join(parts)
        examples.append(Example(pmid, text, spans, pairs))
    return examples


def _trim(text, s, e, label):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e, label


def test_ids(path):
    """PMIDs in a test set: a folder of <PMID>_bioc.json files, or an answer key CSV."""
    path = Path(path)
    if path.is_dir():
        return {f.name.split("_")[0] for f in path.iterdir() if f.is_file()}
    with open(path, encoding="utf-8") as f:
        return {r["PMCID"].strip() for r in csv.DictReader(f)}


def _sentences(text):
    return {x for x in (" ".join(t.split()).casefold()
                        for t in re.split(r"(?<=[.?!])\s+", text)) if len(x) > 60}


def test_sentences(path):
    """Long sentences of the test documents in a BioC folder (empty for a CSV)."""
    path = Path(path)
    if not path.is_dir():
        return set()
    from bioc_input import load_documents
    return set().union(*(_sentences(d.text) for d in load_documents(path)))


def load_training(paths, exclude=()):
    examples = []
    for p in map(Path, paths):
        ex = read_sh_yeast(p) if p.suffix.lower() == ".txt" else read_bioc_gold(p)
        log(f"{p.name}: {len(ex)} abstracts, {sum(len(e.spans) for e in ex)} spans, "
            f"{sum(len(e.pairs) for e in ex)} gold pairs")
        examples += ex
    if exclude:
        ids = set().union(*map(test_ids, exclude))
        sents = set().union(*map(test_sentences, exclude))
        overlap = [e for e in examples if e.doc_id in ids or _sentences(e.text) & sents]
        examples = [e for e in examples if e not in overlap]
        log(f"excluded {len(overlap)} training abstracts found in the test sets "
            f"({', '.join(Path(x).name for x in exclude)})"
            + (f": {', '.join(e.doc_id for e in overlap)}" if overlap else ""))
    return examples


# --- tokenisation ------------------------------------------------------------

def char_labels(text, spans):
    lab = [0] * len(text)
    for s, e, kind in spans:
        for i in range(s, e):
            lab[i] = L2I[f"I-{kind}"]
        if s < e:
            lab[s] = L2I[f"B-{kind}"]
    return lab


def encode(tok, text, max_len, stride):
    return tok(text, return_offsets_mapping=True, return_overflowing_tokens=True,
               truncation=True, max_length=max_len, stride=stride)


def make_features(tok, examples, max_len, stride):
    feats = []
    for ex in examples:
        lab = char_labels(ex.text, ex.spans)
        enc = encode(tok, ex.text, max_len, stride)
        for ids, offs in zip(enc["input_ids"], enc["offset_mapping"]):
            labels = []
            for s, e in offs:
                if s == e:                          # [CLS], [SEP]
                    labels.append(-100)
                    continue
                chunk = lab[s:e]
                b = next((x for x in chunk if LABELS[x].startswith("B-")), None)
                labels.append(b if b is not None else lab[s] or max(chunk, default=0))
            feats.append((ids, labels))
    return feats


def batches(feats, size, pad_id, shuffle):
    import torch
    order = list(range(len(feats)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [feats[j] for j in order[i:i + size]]
        n = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), n), pad_id)
        labels = torch.full((len(chunk), n), -100)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (a, b) in enumerate(chunk):
            ids[k, :len(a)] = torch.tensor(a)
            labels[k, :len(b)] = torch.tensor(b)
            mask[k, :len(a)] = 1
        yield ids, mask, labels


# --- prediction --------------------------------------------------------------

def predict_spans(model, tok, text, max_len, stride, device):
    """[(start, end, 'SF'|'LF', confidence)] for one document; overlapping windows are
    averaged. A span's confidence is the lowest probability the model gave its chosen
    label on any of the span's tokens (the weakest token decides)."""
    import torch
    enc = encode(tok, text, max_len, stride)
    probs = {}
    with torch.no_grad():
        for ids, offs in zip(enc["input_ids"], enc["offset_mapping"]):
            out = model(input_ids=torch.tensor([ids], device=device)).logits[0]
            p = out.softmax(-1).cpu()
            for (s, e), row in zip(offs, p):
                if s != e:
                    acc = probs.setdefault((s, e), [0, 0])
                    acc[0] = acc[0] + row
                    acc[1] += 1
    spans, cur = [], None
    for (s, e), (total, n) in sorted(probs.items()):
        avg = total / n
        idx = int(avg.argmax())
        label, p = LABELS[idx], float(avg[idx])
        if label == "O":
            cur = None
            continue
        bio, kind = label.split("-")
        if cur and cur[2] == kind and bio == "I":
            cur[1] = e
            cur[3] = min(cur[3], p)
        else:
            cur = [s, e, kind, p]
            spans.append(cur)
    out = []
    for s, e, kind, conf in spans:
        s, e = _trim_edges(text, s, e)
        if e > s:
            out.append((s, e, kind, conf))
    return out


OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
CLOSE_TO_OPEN = {v: k for k, v in OPEN_TO_CLOSE.items()}


def _balanced_close(span: str) -> bool:
    """Does the closing bracket at the end of span close an opening one inside it?"""
    close = span[-1]
    depth = 0
    for c in span[:-1]:
        if c == CLOSE_TO_OPEN[close]:
            depth += 1
        elif c == close and depth:
            depth -= 1
    return depth > 0


def _match_open(span: str) -> int:
    """Index in span of the bracket closing the one at span[0], or -1."""
    open_ = span[0]
    depth = 0
    for i, c in enumerate(span):
        if c == open_:
            depth += 1
        elif c == OPEN_TO_CLOSE[open_]:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _balanced_open(span: str) -> bool:
    """Is the opening bracket at the start of span closed inside it (and is the span
    not just wrapped in that pair, as in "(PGE(2))")?"""
    i = _match_open(span)
    return 0 < i < len(span) - 1


def _trim_edges(text, s, e):
    """Strip punctuation from a span's edges, but keep brackets that belong to the
    term: "PGE(2)" and "K(+)" keep their ")", "(+)-catechin" its "(". A bracket
    whose partner is outside the span is stripped as before."""
    changed = True
    while changed and e > s:
        changed = False
        c = text[s]
        if c in OPEN_TO_CLOSE and e - s > 1 and _match_open(text[s:e]) == e - s - 1:
            s, e = s + 1, e - 1                    # wrapped: "(PGE(2))" -> "PGE(2)"
            changed = True
            continue
        if c in EDGE_PUNCT and not (c in OPEN_TO_CLOSE and _balanced_open(text[s:e])):
            s += 1
            changed = True
            continue
        c = text[e - 1]
        if c in EDGE_PUNCT and not (c in CLOSE_TO_OPEN and _balanced_close(text[s:e])):
            e -= 1
            changed = True
    return _close_brackets(text, s, e)


def _close_brackets(text, s, e):
    """Take in the partner of a bracket the span leaves open, when it sits right at the
    span's edge: the model's "lgj(2J" is "lgj(2J)"."""
    if e <= s:
        return s, e
    span = text[s:e]
    for o, c in OPEN_TO_CLOSE.items():
        if span.count(o) == span.count(c) + 1 and text[e:e + 1] == c:
            e += 1
        elif span.count(c) == span.count(o) + 1 and text[s - 1:s] == o:
            s -= 1
    return s, e


PAREN_BEFORE_SF = re.compile(r"\s*[(\[]\s*$")     # gap of "LF (SF"
PAREN_BEFORE_LF = re.compile(r"^\s*[(\[]\s*$")    # gap of "SF (LF"
ATTACHED = re.compile(r"^[)\]]?-?$")              # "(SF)-related", "SF-binding": glued


def _join_split_long_forms(text, sfs, lfs):
    """Rejoin a long form the model split around a short form, as in
    "tubulointerstitial nephritis antigen (TIN-ag)-related protein (TIN-ag-RP)": the
    fragment "-related protein" is glued to the ")" closing (TIN-ag), so the long
    form of TIN-ag-RP runs from "tubulointerstitial" to "protein". The fragment is
    replaced by the joined span; the first part stays, for TIN-ag."""
    out = []
    for l0, l1, kind, conf in lfs:
        k = l0 - 1 if text[l0 - 1:l0] == "-" else l0       # "(TIN-ag)-|related"
        close = k - 1 if k > 0 and text[k - 1] in ")]" else None
        sf = close is not None and next(
            (s for s in sfs if s[1] <= close and not text[s[1]:close].strip()
             and PAREN_BEFORE_SF.search(text[max(0, s[0] - 5):s[0]])), None)
        prev = sf and next((p for p in lfs if p[1] <= sf[0]
                            and PAREN_BEFORE_SF.fullmatch(text[p[1]:sf[0]])), None)
        # Only when the fragment can't define the next short form on its own:
        # "(RP)-high performance liquid chromatography (HPLC)" already starts with H.
        nxt = next((s for s in sfs if s[0] >= l1
                    and PAREN_BEFORE_SF.fullmatch(text[l1:s[0]])), None)
        first = lambda s: next((c.lower() for c in s if c.isalnum()), "")
        if prev and nxt and first(text[l0:l1]) == first(text[nxt[0]:nxt[1]]):
            prev = None
        if prev:
            out.append((prev[0], l1, kind, min(conf, prev[3])))
        else:
            out.append((l0, l1, kind, conf))
    return out


def pair_spans(text, spans):
    """[(sf, lf, sf_conf, lf_conf)]: each short form takes an unused long form beside
    it, with no sentence break between them. The textbook patterns "LF (SF)" and
    "SF (LF)" come first, then the closest; a long form glued to the ")" after the
    short form ("(TIN-ag)-related protein", "dsRNA-binding proteins") is never the
    short form's own."""
    sfs = [s for s in spans if s[2] == "SF"]
    lfs = _join_split_long_forms(text, sfs, [s for s in spans if s[2] == "LF"])
    used, pairs = set(), []
    for s0, s1, _, sf_conf in sfs:
        best = None
        for j, (l0, l1, _, _) in enumerate(lfs):
            if j in used:
                continue
            gap = text[l1:s0] if l1 <= s0 else text[s1:l0] if s1 <= l0 else None
            if gap is None or len(gap) > MAX_PAIR_GAP or re.search(r"[.;]\s", gap):
                continue
            if l1 <= s0:
                if not gap:                       # one word: "fooBAR" is not "foo (BAR)"
                    continue
                rank = 0 if PAREN_BEFORE_SF.fullmatch(gap) else 1
            else:
                if ATTACHED.match(gap):
                    continue
                rank = 0 if PAREN_BEFORE_LF.match(gap) else 1
            if best is None or (rank, len(gap)) < best[0]:
                best = ((rank, len(gap)), j)
        if best:
            used.add(best[1])
            l0, l1, _, lf_conf = lfs[best[1]]
            pairs.append((text[s0:s1], text[l0:l1], sf_conf, lf_conf))
    return pairs


def doc_predictions(model, tok, text, max_len, stride, device):
    """(pairs, unpaired) for one document.
    pairs: [(sf, lf, sf_conf, lf_conf)], one per distinct short form (first occurrence).
    unpaired: [(sf, sf_conf)], short forms the model tagged but never paired with a
    long form anywhere in the document (best confidence over their mentions)."""
    spans = predict_spans(model, tok, text, max_len, stride, device)
    seen, pairs = set(), []
    for sf, lf, sc, lc in pair_spans(text, spans):
        sf, lf = " ".join(sf.split()), " ".join(lf.split())
        if sf not in seen:
            seen.add(sf)
            pairs.append((sf, lf, sc, lc))
    unpaired = {}
    for s, e, kind, conf in spans:
        sf = " ".join(text[s:e].split())
        if kind == "SF" and sf not in seen:
            unpaired[sf] = max(conf, unpaired.get(sf, 0.0))
    return pairs, list(unpaired.items())


def doc_pairs(model, tok, text, max_len, stride, device):
    return doc_predictions(model, tok, text, max_len, stride, device)[0]


def pair_f1(model, tok, examples, max_len, stride, device):
    def n(s):
        return " ".join(s.split()).casefold()
    tp = n_pred = n_gold = 0
    for ex in examples:
        gold = {(n(a), n(b)) for a, b in ex.pairs}
        pred = {(n(a), n(b)) for a, b, *_ in doc_pairs(model, tok, ex.text, max_len, stride, device)}
        tp, n_pred, n_gold = tp + len(gold & pred), n_pred + len(pred), n_gold + len(gold)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


# --- commands ----------------------------------------------------------------

def device_for(name):
    import torch
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cmd_train(a):
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    set_seed(a.seed)
    examples = load_training(a.train, a.exclude)
    if a.limit:
        examples = examples[:a.limit]
    random.Random(a.seed).shuffle(examples)
    n_dev = max(1, int(len(examples) * a.dev_frac))
    dev, train = examples[:n_dev], examples[n_dev:]
    log(f"train {len(train)} abstracts, dev {len(dev)}")

    device = device_for(a.device)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForTokenClassification.from_pretrained(
        a.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)
    feats = make_features(tok, train, a.max_len, a.stride)
    steps = a.epochs * ((len(feats) + a.batch_size - 1) // a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    log(f"{len(feats)} windows, {steps} steps on {device}")

    out_dir = Path(a.model_dir)
    best, history = -1.0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for ids, mask, labels in batches(feats, a.batch_size, tok.pad_token_id, shuffle=True):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                         labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        model.eval()
        f1, p, r = pair_f1(model, tok, dev, a.max_len, a.stride, device)
        history.append({"epoch": epoch, "loss": total, "dev_f1": f1, "dev_p": p, "dev_r": r})
        log(f"epoch {epoch}: loss {total:.2f}  dev pair F1 {f1:.3f} (P {p:.3f} R {r:.3f})  "
            f"{time.time() - t0:.0f}s")
        if f1 > best:
            best = f1
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            log(f"  saved to {out_dir}")
    (out_dir / "training_log.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items() if k != "func"},
         "n_train": len(train), "n_dev": len(dev),
         "dev_ids": [e.doc_id for e in dev], "history": history}, indent=2), encoding="utf-8")
    log(f"best dev pair F1 {best:.3f}")


def cmd_predict(a):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from bioc_input import load_documents
    from main import output_dir_for
    device = device_for(a.device)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(a.model_dir).to(device).eval()
    docs = load_documents(a.input)
    if a.limit:
        docs = docs[:a.limit]
    out = Path(a.out) if a.out else output_dir_for(a.input) / f"{a.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Confidences go to a side file, not the CSV that evaluate.py scores. It is .tsv
    # because evaluate.py treats every *.csv in the output folder as a run.
    conf_out = out.with_name(f"{out.stem}_confidence.tsv")
    t0, rows, n_unpaired = time.time(), [], 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["identifier", "abbreviation", "long_form"])
        for i, doc in enumerate(docs, 1):
            pairs, unpaired = doc_predictions(model, tok, doc.text, a.max_len, a.stride,
                                              device)
            for sf, lf, sc, lc in pairs:
                w.writerow([doc.identifier, sf, lf])
                rows.append((doc.identifier, sf, lf, min(sc, lc), sc, lc))
            # Unpaired short forms are not in the CSV (no long form to score); they go
            # in the side file with an empty long form, for the LLM to define.
            for sf, sc in unpaired:
                rows.append((doc.identifier, sf, "", sc, sc, None))
                n_unpaired += 1
            if i % 200 == 0:
                log(f"  {i}/{len(docs)} documents")
    with open(conf_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["identifier", "abbreviation", "long_form",
                    "confidence", "sf_confidence", "lf_confidence"])
        for r in rows:
            w.writerow([*r[:3], *("" if x is None else f"{x:.4f}" for x in r[3:])])
    n_pairs = len(rows) - n_unpaired
    low = sum(bool(r[2]) and r[3] < a.low_conf for r in rows)
    log(f"{n_pairs} pairs from {len(docs)} documents in {time.time() - t0:.0f}s -> {out}")
    log(f"confidences -> {conf_out}; {low} pairs below {a.low_conf} and {n_unpaired} "
        f"unpaired short forms (candidates for the LLM, see main_bert_llm.py)")


def cmd_download_base(a):
    """Save the preset's Hub weights into models/<name>, sharded like BioLinkBERT-base
    (shards stay under GitHub's 100 MB limit), with the Hub commit in REVISION."""
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer
    m = MODELS[a.model]
    sha = HfApi().model_info(m["hub"], revision=a.revision).sha
    out = m["local"]
    out.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained(m["hub"], revision=sha).save_pretrained(out)
    AutoModel.from_pretrained(m["hub"], revision=sha).save_pretrained(
        out, max_shard_size="90MB", safe_serialization=True)
    (out / "REVISION").write_text(sha + "\n", encoding="utf-8")
    log(f"{m['hub']}@{sha} -> {out}")


def cmd_inspect(a):
    """Show what the readers make of a training file, without torch."""
    ex = load_training(a.train, a.exclude)
    for e in ex[:a.n]:
        print(f"--- {e.doc_id}")
        for s, t, l in e.spans:
            print(f"  {l} {e.text[s:t]!r}")
        print(f"  pairs: {e.pairs}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-len", type=int, default=512)
    common.add_argument("--stride", type=int, default=128)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda")
    common.add_argument("--limit", type=int, help="only the first N documents (smoke tests)")
    common.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL,
                        help="preset that sets the defaults for --base, --model-dir and "
                             "--name (default biolinkbert; 'bert' is bert-base-uncased)")

    t = sub.add_parser("train", parents=[common], help="fine-tune the --model encoder")
    t.add_argument("--train", action="append",
                   help="yeast_abbrev_labeled.txt or a BioC gold .xml (repeatable; "
                        "default data/yeast/yeast_abbrev_labeled.txt)")
    t.add_argument("--exclude", action="append",
                   help="extra test BioC folder or answer key CSV to leave out (repeatable); "
                        "the test sets in this folder are always left out")
    t.add_argument("--base", help="base weights (default: the preset's local copy, else Hub)")
    t.add_argument("--model-dir", help="where to save (default models/<preset>_sh)")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--dev-frac", type=float, default=0.15)
    t.add_argument("--seed", type=int, default=13)
    t.set_defaults(func=cmd_train)

    q = sub.add_parser("predict", parents=[common], help="write a CSV for evaluate.py")
    q.add_argument("input", help="BioC file or folder, e.g. abbrev_corpora_bioc")
    q.add_argument("--model-dir", help="fine-tuned model (default models/<preset>_sh)")
    q.add_argument("--name", help="output CSV name without .csv (default: the preset name)")
    q.add_argument("--out", help="explicit output path instead of outputs/<input>/<name>.csv")
    q.add_argument("--low-conf", type=float, default=0.9,
                   help="report how many pairs fall below this confidence (default 0.9); "
                        "every pair's confidence is in <name>_confidence.tsv either way")
    q.set_defaults(func=cmd_predict)

    d = sub.add_parser("download-base", help="save the --model base weights to models/")
    d.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    d.add_argument("--revision", default="main", help="Hub branch, tag or commit")
    d.set_defaults(func=cmd_download_base)

    i = sub.add_parser("inspect", help="print parsed training spans (no torch needed)")
    i.add_argument("--train", action="append")
    i.add_argument("--exclude", action="append")
    i.add_argument("-n", type=int, default=3)
    i.set_defaults(func=cmd_inspect)

    a = p.parse_args(argv)
    if a.cmd in ("train", "predict"):
        preset = MODELS[a.model]
        a.model_dir = a.model_dir or str(preset["model_dir"])
        if a.cmd == "train":
            a.base = a.base or base_for(a.model)
        else:
            a.name = a.name or preset["name"]
    if hasattr(a, "train"):
        a.train = a.train or [str(x) for x in DEFAULT_TRAIN]
        a.exclude = [str(x) for x in TEST_SETS] + (a.exclude or [])
    sys.stdout.reconfigure(encoding="utf-8")
    a.func(a)


if __name__ == "__main__":
    main()
