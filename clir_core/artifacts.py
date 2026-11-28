# This file loads, validates, and writes queries, relevance judgments, retrieval runs, and artifact metadata.
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import LANGS, SYSTEMS, QUARANTINED, ProjectPaths


def load_queries(path: Path) -> dict[str, str]:
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t", 1)
            if len(p) == 2 and p[0] and p[1]:
                result[p[0]] = p[1]
    return result


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qid, _, docid, rel = parts[:4]
                qrels.setdefault(qid, {})[docid] = int(rel)
    return qrels


def load_run(path: Path) -> dict[str, list[tuple[str, float]]]:
    # TREC evaluation sorts by descending score, then doc ID; dedupe doc IDs.
    results: dict[str, list[tuple[int, str, float]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 6:
                try:
                    rank, score = int(p[3]), float(p[4])
                except ValueError:
                    continue
                if np.isfinite(score):
                    results.setdefault(p[0], []).append((rank, p[2], score))
    result = {}
    for qid, rows in results.items():
        seen = set()
        cleaned = []
        for _, did, score in sorted(rows, key=lambda x: (-x[2], x[1])):
            if did not in seen:
                cleaned.append((did, score))
                seen.add(did)
        result[qid] = cleaned
    return result


def write_run(path: Path, runs: dict, system: str, overwrite=False):
    if path.exists() and not overwrite:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for qid, pairs in runs.items():
            for rank, (doc, score) in enumerate(pairs, 1):
                f.write(f"{qid} Q0 {doc} {rank} {float(score):.8f} {system}\n")
    tmp.replace(path)
    return True


def iter_pool(pool: Path):
    with pool.open(encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) == 2:
                yield i, parts[0], parts[1]


def pool_count(pool: Path):
    with pool.open("rb") as f:
        return sum(
            block.count(b"\n") for block in iter(lambda: f.read(8 * 1024 * 1024), b"")
        )


def selected_passages(pool: Path, docids: set[str]):
    found = {}
    for row, did, txt in iter_pool(pool):
        if did in docids:
            found[did] = {"doc_id": did, "hindi_text": txt, "row": row}
    return found


def audit(p: ProjectPaths, validate_vectors=True):
    query_rows = []
    run_rows = []
    vector_rows = []
    for split in ("dl19", "dl20"):
        for lang in LANGS:
            q = p.queries / f"{lang}.clean.{split}.tsv"
            if q.exists():
                texts = load_queries(q)
                script_ranges = {
                    "hi": (0x0900, 0x097F),
                    "gu": (0x0A80, 0x0AFF),
                    "bn": (0x0980, 0x09FF),
                    "kn": (0x0C80, 0x0CFF),
                }
                suspect = 0
                if lang in script_ranges:
                    lo, hi = script_ranges[lang]
                    suspect = sum(
                        not any(lo <= ord(ch) <= hi for ch in text)
                        for text in texts.values()
                    )
                query_rows.append(
                    dict(
                        language=lang,
                        split=split,
                        topics=len(texts),
                        missing_native_script=suspect,
                        path=str(q),
                    )
                )
            else:
                query_rows.append(
                    dict(
                        language=lang,
                        split=split,
                        topics=None,
                        missing_native_script=None,
                        path=str(q),
                    )
                )
            for system in SYSTEMS:
                rf = p.runs / f"{lang}.clean.{split}.{system}.run"
                run_rows.append(
                    dict(
                        language=lang,
                        split=split,
                        system=system,
                        exists=rf.exists(),
                        queries_in_run=len(load_run(rf)) if rf.exists() else 0,
                        quarantined=system in QUARANTINED,
                    )
                )
    if validate_vectors:
        for sys, cfg in SYSTEMS.items():
            if cfg["type"] in ("lexical", "sparse"):
                continue
            ep = p.embeddings / f"{sys}.pool.fp16.npy"
            row = {
                "system": sys,
                "exists": ep.exists(),
                "path": str(ep),
                "quarantined": sys in QUARANTINED,
            }
            if ep.exists():
                try:
                    arr = np.load(ep, mmap_mode="r")
                    row.update(
                        rows=arr.shape[0], dims=arr.shape[1], dtype=str(arr.dtype)
                    )
                    indices = (
                        np.linspace(0, len(arr) - 1, min(32, len(arr)), dtype=int)
                        if len(arr)
                        else []
                    )
                    vecs = np.asarray(arr[indices], dtype=np.float32)
                    norms = np.linalg.norm(vecs, axis=1)
                    row.update(
                        finite_fraction=round(float(np.isfinite(vecs).mean()), 4),
                        mean_norm=round(float(norms.mean()), 5),
                        max_abs=round(float(np.abs(vecs).max()), 5),
                        expected_dim=cfg["dim"],
                        dim_valid=(arr.ndim == 2 and arr.shape[1] == cfg["dim"]),
                    )
                except Exception as e:
                    row["error"] = str(e)
            vector_rows.append(row)
    return pd.DataFrame(query_rows), pd.DataFrame(run_rows), pd.DataFrame(vector_rows)


def write_audit_reports(p: ProjectPaths):
    p.report.mkdir(parents=True, exist_ok=True)
    tables = audit(p)
    for name, table in zip(
        ("query_coverage", "run_coverage", "embedding_health"), tables
    ):
        table.to_csv(p.report / f"{name}.csv", index=False)
    return tables
