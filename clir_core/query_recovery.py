# This file recovers and normalizes multilingual query text from the SqCLIRIL dataset sources.
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Callable

from .artifacts import load_qrels, load_queries
from .config import LANGS, ProjectPaths

REPO = "irlab-daiict/SqCLIRIL"
NAME = {
    "hi": "hindi",
    "en": "english",
    "gu": "gujarati",
    "bn": "bengali",
    "kn": "kannada",
}
SCRIPT = {
    "hi": (0x0900, 0x097F),
    "gu": (0x0A80, 0x0AFF),
    "bn": (0x0980, 0x09FF),
    "kn": (0x0C80, 0x0CFF),
}


def source_filename(lang, split):
    if lang not in NAME or split not in ("dl19", "dl20"):
        raise ValueError((lang, split))
    language = NAME[lang]
    return f"text/{language}/trec_{split}_{language}_query.tsv"


def _id_cell(cell):
    cell = str(cell).strip().lstrip("\ufeff").strip("\"' ")
    if re.fullmatch(r"\d+\.0", cell):
        cell = cell[:-2]
    return cell if re.fullmatch(r"\d+", cell) else None


def parse_sqcliril_text(path: Path, expected_ids: set[str]) -> dict[str, str]:
    rows = {}
    duplicates = []
    examples = []
    with Path(path).open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for line_num, line in enumerate(fh, 1):
            line = line.strip("\r\n")
            if not line.strip():
                continue
            cells = next(csv.reader([line], delimiter="\t"))
            if len(cells) < 2:
                examples.append((line_num, line[:85]))
                continue
            first, last = _id_cell(cells[0]), _id_cell(cells[-1])
            if first in expected_ids:
                qid = first
                text = "\t".join(cells[1:]).strip()
            elif last in expected_ids and len(cells) == 2:
                qid = last
                text = cells[0].strip()
            else:
                continue
            if not text or text.lower() in ("nan", "none", "null"):
                continue
            if qid in rows and rows[qid] != text:
                duplicates.append(qid)
            else:
                rows[qid] = text
    if duplicates:
        raise ValueError(f"Conflicting duplicate qids in {path}: {duplicates[:8]}")
    if not rows:
        raise ValueError(
            f"No explicit qrel-matching topic IDs parsed from {path}. Preview: {examples[:4]}. Please share the first 5 lines; never assume row order."
        )
    return rows


def script_report(queries: dict[str, str], lang: str) -> dict:
    if lang not in SCRIPT:
        return {
            "language": lang,
            "expected_script_fraction": None,
            "devanagari_fraction": None,
            "script_ok": True,
        }
    low, high = SCRIPT[lang]
    letters = [ord(c) for q in queries.values() for c in q if c.isalpha()]
    frac = sum(low <= x <= high for x in letters) / max(1, len(letters))
    hindi = sum(0x0900 <= x <= 0x097F for x in letters) / max(1, len(letters))
    return {
        "language": lang,
        "expected_script_fraction": round(frac, 4),
        "devanagari_fraction": round(hindi, 4),
        "script_ok": frac >= 0.50 and (lang == "hi" or hindi < 0.35),
    }


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def recover_clean_queries(
    p: ProjectPaths,
    *,
    allow_download=True,
    download_fn: Callable | None = None,
    strict=True,
):
    p.queries.mkdir(parents=True, exist_ok=True)
    report = []
    problems = []
    source_dir = p.data / "raw" / "SqCLIRIL_text_asr"
    for split in ("dl19", "dl20"):
        qrels_path = p.queries / f"qrels.{split}.txt"
        if not qrels_path.exists():
            raise FileNotFoundError(f"Official qrels missing: {qrels_path}")
        expected = set(load_qrels(qrels_path))
        if not expected:
            raise ValueError(f"No valid qrels: {qrels_path}")
        for lang in LANGS:
            dest = p.queries / f"{lang}.clean.{split}.tsv"
            row = {
                "split": split,
                "language": lang,
                "expected_topics": len(expected),
                "path": str(dest),
            }
            if dest.exists():
                qs = load_queries(dest)
                provenance = "existing_canonical_file"
                source = dest
            else:
                rel = source_filename(lang, split)
                local = source_dir / rel
                if local.exists():
                    source = local
                elif allow_download:
                    if download_fn is None:
                        try:
                            from huggingface_hub import hf_hub_download
                        except ImportError as e:
                            raise ImportError(
                                "Install: pip install -q huggingface_hub"
                            ) from e
                        download_fn = hf_hub_download
                    try:
                        source = Path(
                            download_fn(
                                repo_id=REPO,
                                filename=rel,
                                repo_type="dataset",
                                local_dir=str(source_dir),
                            )
                        )
                    except Exception as e:
                        row.update(status="DOWNLOAD_FAILED", error=str(e))
                        report.append(row)
                        problems.append(f"{lang}/{split}: {e}")
                        continue
                else:
                    row.update(status="SOURCE_NOT_CACHED", error=str(local))
                    report.append(row)
                    problems.append(str(local))
                    continue
                try:
                    qs = parse_sqcliril_text(source, expected)
                except Exception as e:
                    row.update(status="INVALID_SOURCE", error=str(e))
                    report.append(row)
                    problems.append(str(e))
                    continue
                provenance = f"SqCLIRIL:{rel}"
            missing = sorted(expected - set(qs))
            extra = sorted(set(qs) - expected)
            scripts = script_report(qs, lang)
            row.update(
                found_topics=len(qs),
                missing_topic_ids=missing[:10],
                extra_topic_ids=extra[:10],
                source=str(source),
                source_sha256=_sha256(source),
                provenance=provenance,
                **scripts,
            )
            if missing or extra or not scripts["script_ok"]:
                row["status"] = "INVALID_COVERAGE_OR_SCRIPT"
                problems.append(
                    f"{lang}/{split}: missing={len(missing)} extra={len(extra)} script={scripts}"
                )
            else:
                if not dest.exists():
                    tmp = dest.with_suffix(".tsv.tmp")
                    with tmp.open("w", encoding="utf-8") as f:
                        for qid in sorted(
                            qs, key=lambda x: int(x) if x.isdigit() else x
                        ):
                            f.write(
                                f"{qid}\t{qs[qid].replace(chr(9),' ').replace(chr(10),' ')}\n"
                            )
                    tmp.replace(dest)
                row["status"] = "READY"
            report.append(row)
            print(
                f"[{row['status']:>28}] {lang}/{split}: {row.get('found_topics',0)}/{len(expected)} | {row.get('provenance','')}",
                flush=True,
            )
    p.report.mkdir(parents=True, exist_ok=True)
    (p.report / "query_recovery_manifest.json").write_text(
        json.dumps(
            {"source_dataset": REPO, "rows": report}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    if problems and strict:
        raise RuntimeError(
            "Unable to verify all five languages. No fake scores created:\n"
            + "\n".join(problems)
            + "\nSee artifacts/metrics/a1_completion/query_recovery_manifest.json"
        )
    return report
