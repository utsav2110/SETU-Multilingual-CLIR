# This file builds and manages a Qdrant demo vector database for a selected subset of the passage pool.
from __future__ import annotations
import hashlib, json, os, math
from pathlib import Path
import numpy as np
from .config import ProjectPaths, SYSTEMS, QUARANTINED
from .artifacts import load_qrels, load_run, iter_pool

COLLECTION = "hindi_evidence"


def _source_metadata(p, system):
    ep = p.embeddings / f"{system}.pool.fp16.npy"
    return {
        "system": system,
        "embedding_file": str(ep),
        "embedding_bytes": ep.stat().st_size,
        "pool_file": str(p.pool),
        "pool_bytes": p.pool.stat().st_size,
        "dimension": SYSTEMS[system]["dim"],
    }


def choose_demo_docids(p: ProjectPaths, cap=12_000):
    judged = set()
    for split in ("dl19", "dl20"):
        qp = p.queries / f"qrels.{split}.txt"
        if qp.exists():
            judged.update(d for docs in load_qrels(qp).values() for d in docs)
    ordered = list(sorted(judged))
    seen = set(ordered)
    target = max(int(cap), len(judged))
    print(
        f"[1/5] Judged doc IDs: {len(judged):,}; requested cap: {cap:,}; effective target: {target:,}",
        flush=True,
    )
    if len(ordered) >= target:
        print(
            "[1/5] Judged IDs fill target; skipping all run-file parsing.", flush=True
        )
        return set(ordered), len(judged)
    files = sorted(
        p.runs.glob("*.clean.*.run"),
        key=lambda f: (
            ".S2_me5_base.run" not in f.name,
            ".S0_bm25.run" not in f.name,
            f.name,
        ),
    )
    for file_idx, file in enumerate(files, 1):
        run = load_run(file)
        for depth in range(100):
            for qid in sorted(run):
                cand = run[qid]
                if depth < len(cand):
                    did = cand[depth][0]
                    if did not in seen:
                        seen.add(did)
                        ordered.append(did)
                        if len(ordered) >= target:
                            print(
                                f"[1/5] Selected {len(ordered):,} IDs after {file_idx} run files.",
                                flush=True,
                            )
                            return set(ordered), len(judged)
        if file_idx % 5 == 0:
            print(
                f"[1/5] Read {file_idx}/{len(files)} runs; selected {len(ordered):,} IDs",
                flush=True,
            )
    print(
        f"[1/5] Selected {len(ordered):,} IDs (fewer available than target)", flush=True
    )
    return set(ordered), len(judged)


def build_demo_database(
    p: ProjectPaths, system="S2_me5_base", cap=12_000, batch_size=256, force=False
):
    if system in QUARANTINED:
        raise ValueError("Excluded invalid embedding system")
    if SYSTEMS.get(system, {}).get("type") not in {"e5", "bge", "qwen"}:
        raise ValueError("Choose a supported dense system")
    ep = p.embeddings / f"{system}.pool.fp16.npy"
    if not ep.exists():
        raise FileNotFoundError(f"Missing original saved vectors: {ep}")
    if not p.pool.exists():
        raise FileNotFoundError(p.pool)
    meta = _source_metadata(p, system)
    pending = p.manifest.with_suffix(".pending.json")
    if p.manifest.exists() and not force:
        prior = json.loads(p.manifest.read_text(encoding="utf-8"))
        if all(prior.get(k) == v for k, v in meta.items()) and p.vector_path.exists():
            print("[skip] Existing matching Qdrant database, no rebuilding", flush=True)
            return dict(prior, skipped=True)
        raise RuntimeError(
            "An incompatible Qdrant collection exists; inspect and explicitly force a rebuild"
        )
    if pending.exists() and not force:
        prior_pending = json.loads(pending.read_text(encoding="utf-8"))
        if not all(prior_pending.get(k) == v for k, v in meta.items()):
            raise RuntimeError(
                "Existing partial import belongs to another source/model. Inspect before --force rebuild."
            )
    elif p.vector_path.exists() and not force and not p.manifest.exists():
        raise RuntimeError(
            "Unidentified partial Qdrant directory; inspect it and pass force=True to replace only derived DB"
        )

    import shutil, tempfile, time

    p.manifest.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(
        json.dumps(
            {**meta, "state": "import_in_progress", "idempotent_upserts": True},
            indent=2,
        ),
        encoding="utf-8",
    )
    t0 = time.monotonic()
    selected, n_judged = choose_demo_docids(p, cap)
    scratch_parent = Path("/content") if Path("/content").exists() else None
    with tempfile.TemporaryDirectory(
        prefix="clir_qdrant_build_", dir=str(scratch_parent) if scratch_parent else None
    ) as tmp:
        temp = Path(tmp)
        source_ep = ep
        source_pool = p.pool
        try:
            available = shutil.disk_usage(temp).free
            need = ep.stat().st_size + p.pool.stat().st_size
            if available > need * 2 + 1_000_000_000:
                print(
                    f"[2/5] Copying source files to local scratch for faster reads ({need/1e9:.2f} GB).",
                    flush=True,
                )
                source_ep = temp / ep.name
                source_pool = temp / p.pool.name
                shutil.copyfile(ep, source_ep)
                shutil.copyfile(p.pool, source_pool)
            else:
                print(
                    "[2/5] Insufficient scratch disk; reading original source files without copying.",
                    flush=True,
                )
        except OSError as ex:
            print(
                f"[2/5] Local source staging unavailable ({ex}); using Drive sources.",
                flush=True,
            )
            source_ep = ep
            source_pool = p.pool
        arr = np.load(source_ep, mmap_mode="r")
        if arr.ndim != 2 or arr.shape[1] != meta["dimension"]:
            raise ValueError("Incompatible embedding file shape")
        rows = []
        texts = []
        ids = []
        count = 0
        print(
            "[3/5] Scanning pool once; verifying embedding row alignment...", flush=True
        )
        for row, did, txt in iter_pool(source_pool):
            count += 1
            if did in selected:
                rows.append(row)
                texts.append(txt)
                ids.append(did)
        if count != len(arr):
            raise ValueError(f"Pool {count} rows != embedding {len(arr)} rows: abort")
        if not rows:
            raise ValueError(
                "No run/qrel IDs found in pool: cannot build trustworthy demo"
            )
        print(
            f"[3/5] Found {len(rows):,} selected rows from {count:,} pool entries.",
            flush=True,
        )

        from qdrant_client import QdrantClient, models

        local_db = temp / "qdrant_demo"
        client = QdrantClient(path=str(local_db))
        imported = 0
        try:
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=meta["dimension"], distance=models.Distance.COSINE
                ),
            )
            print("[4/5] Importing into Qdrant on LOCAL disk, not Drive...", flush=True)
            for st in range(0, len(rows), batch_size):
                points = []
                for j in range(st, min(len(rows), st + batch_size)):
                    vec = np.asarray(arr[rows[j]], dtype=np.float32)
                    if not np.all(np.isfinite(vec)) or np.linalg.norm(vec) < 1e-8:
                        continue
                    points.append(
                        models.PointStruct(
                            id=int(rows[j] + 1),
                            vector=vec.tolist(),
                            payload={
                                "doc_id": ids[j],
                                "hindi_text": texts[j],
                                "source_row": int(rows[j]),
                            },
                        )
                    )
                if points:
                    client.upsert(collection_name=COLLECTION, points=points, wait=True)
                imported += len(points)
                if (
                    st == 0
                    or (st // batch_size + 1) % 10 == 0
                    or st + batch_size >= len(rows)
                ):
                    print(
                        f"[4/5] Qdrant: {min(st+batch_size,len(rows)):,}/{len(rows):,} rows inspected; {imported:,} vectors stored ({time.monotonic()-t0:.0f}s elapsed)",
                        flush=True,
                    )
            count_indexed = client.count(collection_name=COLLECTION, exact=True).count
        finally:
            client.close()
        print(
            f"[5/5] Copying completed local Qdrant collection ({count_indexed:,} vectors) back to Drive...",
            flush=True,
        )
        p.vector_path.parent.mkdir(parents=True, exist_ok=True)
        if p.vector_path.exists():
            if not (force or pending.exists()):
                raise RuntimeError(
                    "Existing derived DB detected. Rerun with force=True only if you intend to replace it"
                )
            shutil.rmtree(p.vector_path)
        shutil.copytree(local_db, p.vector_path)
        report = {
            **meta,
            "selected_ids": len(selected),
            "judged_ids_selected": n_judged,
            "indexed": count_indexed,
            "missing_from_pool": len(selected) - len(rows),
            "scope": "subset of original shared pool; not all 8.84M IndicMARCO passages",
            "source": "existing cached passage embeddings (no re-encoding)",
            "build_method": "Colab local scratch -> Drive",
        }
        manifest_tmp = p.manifest.with_suffix(".manifest.tmp")
        manifest_tmp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(manifest_tmp, p.manifest)
        if pending.exists():
            pending.unlink()
        print(f"[done] Database ready in {time.monotonic()-t0:.0f}s", flush=True)
        return report


class VectorStore:
    def __init__(self, p: ProjectPaths, system="S2_me5_base"):
        from qdrant_client import QdrantClient

        if os.getenv("CLIR_USE_FULL_QDRANT", "false").lower() == "true":
            manifest_file = (
                p.root / "artifacts" / "vector_db" / "qdrant_full_s4.manifest.json"
            )
            if not manifest_file.exists():
                raise RuntimeError("Full 500k Qdrant manifest missing")
            manifest = json.loads(manifest_file.read_text(encoding="utf8"))
            if manifest.get("state") != "complete" or manifest.get(
                "indexed"
            ) != manifest.get("pool_rows"):
                raise RuntimeError(
                    "The complete full-pool Qdrant import has not been verified"
                )
            expected = {
                "system": system,
                "dim": SYSTEMS[system]["dim"],
                "embedding_size_bytes": (p.embeddings / f"{system}.pool.fp16.npy")
                .stat()
                .st_size,
                "pool_size_bytes": p.pool.stat().st_size,
                "pool_file": str(p.pool),
                "embedding_file": str(p.embeddings / f"{system}.pool.fp16.npy"),
            }
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise RuntimeError(f"Full-pool source mismatch: {key}")
            self.client = QdrantClient(
                url=os.getenv("CLIR_QDRANT_URL", "http://127.0.0.1:6339"), timeout=60
            )
            actual = self.client.count(collection_name=COLLECTION, exact=True).count
            if actual != manifest["pool_rows"]:
                raise RuntimeError(
                    f'Full Qdrant count mismatch: {actual} != {manifest["pool_rows"]}'
                )
        else:
            if not p.manifest.exists():
                raise RuntimeError(
                    "No Qdrant manifest: run notebook's vector DB build cell first"
                )
            manifest = json.loads(p.manifest.read_text(encoding="utf-8"))
            if manifest["system"] != system:
                raise RuntimeError(
                    f"DB uses {manifest['system']} but live model configured {system}. Choose matching model."
                )
            expected = _source_metadata(p, system)
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise RuntimeError(
                        f"Source data changed: {key}. Rebuild Qdrant after verifying alignment"
                    )
            self.client = QdrantClient(path=str(p.vector_path))
        self.system = system
        self.manifest = manifest

    def search(self, embedding, k=20):
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.manifest.get("dimension", self.manifest.get("dim")):
            raise ValueError("query/document vector dimensions differ")
        hits = self.client.query_points(
            collection_name=COLLECTION, query=vec.tolist(), limit=k, with_payload=True
        ).points
        return [
            {
                "doc_id": str(h.payload["doc_id"]),
                "hindi_text": h.payload["hindi_text"],
                "dense_score": float(h.score),
                "score": float(h.score),
                "source_row": h.payload["source_row"],
                "rank": i + 1,
            }
            for i, h in enumerate(hits)
        ]

    def close(self):
        self.client.close()
