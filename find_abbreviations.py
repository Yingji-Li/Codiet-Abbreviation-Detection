"""Rule stage: abbreviation scanner plus Schwartz-Hearst long-form matching.

Each term gets a status: exact (initials match), flag (S-H match, not exact)
or none (no bracket definition found).
"""
import unicodedata
from collections import Counter, defaultdict

import regex as re

# ------------------------------------------------------------------ scanner

SPLIT = re.compile(r"[\s,.;\p{Ps}\p{Pe}]+")
EDGES = re.compile(r"^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$")

CAP = r"[[\p{Lu}\p{Greek}]&&\p{L}]"     # uppercase or Greek letter
LOWER = r"[\p{Ll}--\p{Greek}]"          # lowercase, non-Greek letter
NOT_LOWER = r"[^\p{Ll}--\p{Greek}]"
SEP = r"[\p{Pd}−/⁄∕]"                   # any dash or slash

DIGITS_COLON = re.compile(r"\d+(?::\d+)+")
ALLOWED = re.compile(rf"(?:[\p{{L}}\p{{N}}]|{SEP})+", re.V1)
RULES = [
    ("1 all caps",       re.compile(rf"(?:{CAP}|{SEP}){{2,}}", re.V1)),
    ("2 cap + no lower", re.compile(rf"{CAP}(?:{NOT_LOWER})+", re.V1)),
    ("3 digit + caps",   re.compile(rf"\d(?=.*{CAP})(?:{NOT_LOWER})+", re.V1)),
]


def tokenise(text):
    for tok in SPLIT.split(text):
        tok = EDGES.sub("", tok)
        if tok:
            yield tok


def match_rule(term):
    """Name of the first scanner rule the term matches, or None."""
    if len(term) < 2:
        return None
    if DIGITS_COLON.fullmatch(term):
        return "5 digits+colon"
    if not ALLOWED.fullmatch(term):
        return None
    for name, pattern in RULES:
        if pattern.fullmatch(term):
            return name
    caps = len(re.findall(CAP, term, flags=re.V1))
    if caps >= 2 and caps >= len(re.findall(LOWER, term, flags=re.V1)):
        return "4 caps >= lower"
    return None


# --------------------------------------------------------- Schwartz-Hearst

PAREN = re.compile(r"\(([^()]*)\)")
CLAUSE_BREAK = re.compile(r"[.;!?:](?=\s)|[\p{Ps}\p{Pe}]|\n[^\S\n]*\n")
WORD_SPLIT = re.compile(rf"(?:\s|{SEP})+", re.V1)
STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
             "of", "on", "or", "the", "to", "with"}
LOOKBACK_CHARS = 400


def _fold(ch):
    """Lowercase one char; Greek letters become their name's initial (α -> a)."""
    if ch == "µ":
        return "m"
    if re.match(r"\p{Greek}", ch):
        name = unicodedata.name(ch, "").split("LETTER ")[-1].replace("FINAL ", "")
        return name[:1].lower() or ch
    low = ch.lower()
    return low if len(low) == 1 else ch


def _fold_str(s):
    return "".join(_fold(c) for c in s)


def _valid_short_form(sf):
    return (2 <= len(sf) <= 10
            and len(sf.split()) <= 2
            and sf[0].isalnum()
            and any(c.isalpha() for c in sf)
            and not sf.islower())


def _best_long_form(sf, lf):
    """Shortest suffix of lf containing sf's characters in order, or None."""
    s, l = _fold_str(sf), _fold_str(lf)
    si, li = len(s) - 1, len(l) - 1
    while si >= 0:
        c = s[si]
        if not c.isalnum():
            si -= 1
            continue
        while li >= 0 and (l[li] != c or
                           (si == 0 and li > 0 and l[li - 1].isalnum())):
            li -= 1
        if li < 0:
            return None
        li -= 1
        si -= 1
    start = lf.rfind(" ", 0, li + 1) + 1
    return lf[start:]


def _initials(lf, skip_stopwords=False):
    out = []
    for w in WORD_SPLIT.split(lf):
        w = EDGES.sub("", w)
        if not w or (skip_stopwords and w.lower() in STOPWORDS):
            continue
        out.append(w if w.isdigit() else _fold(w[0]))
    return "".join(out)


def _classify(sf, lf, reversed_pattern):
    """(status, reason)"""
    target = "".join(c for c in _fold_str(sf) if c.isalnum())
    targets = {target}
    if sf.endswith("s") and len(target) > 2:       # plurals: ESTs, mAbs
        targets.add(target[:-1])
    reasons = ["reversed: SF (long form)"] if reversed_pattern else []
    if _initials(lf) in targets:
        return ("flag" if reasons else "exact"), "; ".join(reasons)
    if _initials(lf, skip_stopwords=True) in targets:
        reasons.append("stopwords skipped")
    else:
        reasons.append("letters not all word initials")
    return "flag", "; ".join(reasons)


def _window(text, end):
    before = text[max(0, end - LOOKBACK_CHARS):end]
    return CLAUSE_BREAK.split(before)[-1].strip()


def find_definitions(text):
    """All (short form, long form) bracket definitions, in text order."""
    found = []
    for m in PAREN.finditer(text):
        inside = re.split(r"[;,]\s", m.group(1).strip())[0].strip()
        before = _window(text, m.start())
        if not inside or not before:
            continue

        if len(inside.split()) > 2:                 # "SF (long form)"
            sf = EDGES.sub("", before.split()[-1])
            candidate, reversed_pattern = inside, True
            if not _valid_short_form(sf):
                continue
            if len(candidate.split()) > min(len(sf) + 5, len(sf) * 2):
                continue
        else:                                       # "long form (SF)"
            sf, reversed_pattern = inside, False
            if not _valid_short_form(sf):
                continue
            candidate = " ".join(before.split()[-min(len(sf) + 5, len(sf) * 2):])

        lf = _best_long_form(sf, candidate)
        if not lf:
            continue
        lf = lf.strip()
        if len(lf) <= len(sf) or sf.lower() in {w.lower() for w in WORD_SPLIT.split(lf)}:
            continue
        status, reason = _classify(sf, lf, reversed_pattern)
        found.append({"short": sf, "long": lf, "status": status,
                      "reason": reason, "pos": m.start()})
    return found


def _pick_definitions(defs):
    """One long form per short form: exact first, then most frequent.
    Short forms with conflicting long forms are flagged."""
    by_sf = defaultdict(list)
    for d in defs:
        by_sf[d["short"]].append(d)
    chosen = {}
    for sf, ds in by_sf.items():
        freq = Counter(d["long"].lower() for d in ds)
        best = dict(min(ds, key=lambda d: (d["status"] != "exact",
                                           -freq[d["long"].lower()], d["pos"])))
        if len(freq) > 1:
            others = sorted({d["long"] for d in ds
                             if d["long"].lower() != best["long"].lower()})
            best["status"] = "flag"
            best["reason"] = "; ".join(
                filter(None, [best["reason"], "other long forms: " + " | ".join(others)]))
        chosen[sf] = best
    return chosen


def find_long_forms(text, min_count=2):
    """Rows {term, count, rule, status, long_form, reason} for every candidate."""
    counts = Counter(tokenise(text))
    defs = _pick_definitions(find_definitions(text))
    rows = []
    for term, n in counts.most_common():
        if n < min_count or not (rule := match_rule(term)):
            continue
        d = defs.pop(term, None)
        rows.append({"term": term, "count": n, "rule": rule,
                     "status": d["status"] if d else "none",
                     "long_form": d["long"] if d else "",
                     "reason": d["reason"] if d else ""})
    for sf, d in defs.items():                     # defined but missed by the scanner
        rows.append({"term": sf, "count": counts.get(sf, 1),
                     "rule": match_rule(sf) or "S-H only",
                     "status": d["status"], "long_form": d["long"],
                     "reason": "; ".join(filter(None, [d["reason"], "not found by scanner"]))})
    return rows
