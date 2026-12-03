"""Load .txt, BioC XML and BioC JSON files (or a folder of them) as Documents."""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

SUFFIXES = (".txt", ".xml", ".json")
PASSAGE_SEP = "\n\n"        # the rule matcher never crosses a blank line

_ID_KEYS = {
    "pmcid": "pmcid", "pmc": "pmcid", "article-id_pmc": "pmcid", "article-id_pmcid": "pmcid",
    "pmid": "pmid", "article-id_pmid": "pmid",
    "doi": "doi", "article-id_doi": "doi",
}
_PMCID = re.compile(r"^(?:PMC)?(\d+)$", re.IGNORECASE)

# BioC passages in these IAO sections are dropped on load, so no later stage sees them.
SECTION_TO_REMOVE = frozenset([
    'IAO:0000320', 'IAO:0000325', 'IAO:0000326', 'IAO:0000323', 'IAO:0000623',
    'IAO:0000616', 'IAO:0000611', 'IAO:0000324', 'IAO:0000634', 'IAO:0000607',
    'IAO:0000620', 'IAO:0000618', 'IAO:0000606', 'IAO:0000637',
])


@dataclass
class Document:
    doc_id: str
    text: str
    source: Path
    ids: dict = field(default_factory=dict)

    @property
    def identifier(self) -> str:
        """PMCID, else PMID, else DOI, else doc_id."""
        for key in ("pmcid", "pmid", "doi"):
            if self.ids.get(key):
                return self.ids[key]
        return self.doc_id


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def _join(parts) -> str:
    return PASSAGE_SEP.join(p.strip() for p in parts if p and p.strip())


def _clean_id(key: str, value) -> str | None:
    value = str(value or "").strip()
    if key == "pmcid":
        m = _PMCID.match(value)
        return f"PMC{m.group(1)}" if m else None
    if key == "pmid":
        return value if value.isdigit() else None
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value, flags=re.I)
    return value if value.startswith("10.") else None


def _ids_from_infons(*infon_dicts) -> dict:
    ids = {}
    for infons in infon_dicts:
        for k, v in (infons or {}).items():
            key = _ID_KEYS.get(str(k).strip().lower())
            if key and key not in ids and (cleaned := _clean_id(key, v)):
                ids[key] = cleaned
    return ids


def _is_removed_section(infons: dict) -> bool:
    """True if any iao_id_N infon names a section in SECTION_TO_REMOVE."""
    return any(str(k).lower().startswith("iao_id") and str(v).strip() in SECTION_TO_REMOVE
               for k, v in (infons or {}).items())


def _pmcid_from_name(*names: str) -> dict:
    for name in names:
        m = re.match(r"PMC(\d+)(?![0-9])", name or "", re.IGNORECASE)
        if m:
            return {"pmcid": f"PMC{m.group(1)}"}
    return {}


def _xml_infons(elem: ET.Element) -> dict:
    return {i.get("key"): i.text for i in elem.findall("infon") if i.get("key")}


def _xml_passage_text(passage: ET.Element) -> str:
    text = passage.findtext("text")
    if text and text.strip():
        return text
    return " ".join(s.findtext("text") or "" for s in passage.iter("sentence"))


def _load_bioc_xml(path: Path) -> list[tuple[str | None, str, dict]]:
    root = ET.parse(path).getroot()
    out = []
    for d in root.iter("document"):
        passages = [p for p in d.iter("passage")
                    if not _is_removed_section(_xml_infons(p))]
        ids = _ids_from_infons(_xml_infons(d), _xml_infons(root),
                               *(_xml_infons(p) for p in passages))
        out.append(((d.findtext("id") or "").strip() or None,
                    _join(_xml_passage_text(p) for p in passages), ids))
    return out


def _json_passage_text(passage: dict) -> str:
    text = passage.get("text")
    if isinstance(text, str) and text.strip():
        return text
    return " ".join(s.get("text") or "" for s in passage.get("sentences") or []
                    if isinstance(s, dict))


def _load_bioc_json(path: Path) -> list[tuple[str | None, str, dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for coll in data if isinstance(data, list) else [data]:
        if not isinstance(coll, dict) or not isinstance(coll.get("documents"), list):
            raise ValueError("not a BioC collection (no 'documents' list)")
        for d in coll["documents"]:
            passages = [p for p in d.get("passages") or [] if isinstance(p, dict)
                        and not _is_removed_section(p.get("infons"))]
            ids = _ids_from_infons(d.get("infons"), coll.get("infons"),
                                   *(p.get("infons") for p in passages))
            out.append((str(d.get("id") or "").strip() or None,
                        _join(_json_passage_text(p) for p in passages), ids))
    return out


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [Document(path.stem, path.read_text(encoding="utf-8"), path,
                         _pmcid_from_name(path.stem))]
    if suffix not in SUFFIXES:
        raise ValueError(f"unsupported file type {suffix!r}")
    raw = _load_bioc_xml(path) if suffix == ".xml" else _load_bioc_json(path)
    docs = []
    for i, (doc_id, text, ids) in enumerate(raw, 1):
        doc_id = doc_id or (path.stem if len(raw) == 1 else f"{path.stem}#{i}")
        if not text:
            _warn(f"{path.name}: document {doc_id!r} has no passage text, skipped")
            continue
        if "pmcid" not in ids:
            ids = {**ids, **_pmcid_from_name(doc_id, path.stem)}
        docs.append(Document(doc_id, text, path, ids))
    return docs


def load_documents(path: str | Path, recursive: bool = False) -> list[Document]:
    """Every document in a file or folder; unreadable files are skipped."""
    path = Path(path)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(p for p in (path.rglob("*") if recursive else path.iterdir())
                       if p.is_file() and p.suffix.lower() in SUFFIXES
                       and not p.name.startswith("."))
    else:
        raise FileNotFoundError(path)

    docs, seen = [], set()
    for f in files:
        try:
            file_docs = load_file(f)
        except (OSError, UnicodeDecodeError, ET.ParseError, ValueError) as e:
            _warn(f"{f}: {e}, skipped")
            continue
        for d in file_docs:
            if d.doc_id in seen:
                new_id = f"{f.stem}:{d.doc_id}"
                _warn(f"duplicate doc_id {d.doc_id!r} in {f.name}, using {new_id!r}")
                d.doc_id = new_id
            seen.add(d.doc_id)
            docs.append(d)
    return docs
