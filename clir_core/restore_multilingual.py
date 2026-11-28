# This file restores or validates clean multilingual queries and prepares retrieval runs for each language.
from __future__ import annotations
import gc
import json
from pathlib import Path
import numpy as np

from .config import SYSTEMS, LANGS, QUARANTINED, ProjectPaths
from .artifacts import iter_pool, load_queries, load_qrels, load_run, write_run
from .encoder import QueryEncoder


def missing_clean_requests(p, system, splits=("dl19", "dl20")):
    requested = []
    for split in splits:
        qrel_ids = set(load_qrels(p.queries / f"qrels.{split}.txt"))
        for lang in LANGS:
            source = p.queries / f"{lang}.clean.{split}.tsv"
            out = p.runs / f"{lang}.clean.{split}.{system}.run"
            if not source.exists():
                raise FileNotFoundError(
                    f"Missing query text: {source}. Run query recovery first."
                )
            qs = load_queries(source)
            if set(qs) != qrel_ids:
                raise ValueError(
                    f"Query ID mismatch for {source}: {len(set(qs)^qrel_ids)} mismatched IDs"
                )
            if not out.exists():
                requested.append((source, out, qs))
    return requested


def _read_pool_doc_ids(p):
    doc_ids = [d for _, d, _ in iter_pool(p.pool)]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError(
            "Duplicate pool document IDs. Cannot map embedding rows safely."
        )
    return doc_ids


def _dense_search(
    queries,
    passage_memmap,
    k=100,
    progress=True,
    prefer_gpu=True,
    index_file: Path | None = None,
):
    nq = len(queries)
    n = len(passage_memmap)
    k = min(k, n)
    if prefer_gpu:
        try:
            import torch

            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False
        if use_gpu:
            device = torch.device("cuda")
            q = torch.tensor(queries, device=device, dtype=torch.float32)
            best_scores = torch.empty((nq, 0), device=device, dtype=torch.float32)
            best_idx = torch.empty((nq, 0), device=device, dtype=torch.int64)
            chunk_size = 12000
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                block = torch.tensor(
                    np.asarray(passage_memmap[start:end], dtype=np.float32),
                    device=device,
                )
                sims = q @ block.T
                counts = min(k, end - start)
                scores, ix = torch.topk(sims, counts, dim=1)
                ix = ix + start
                merged = torch.cat((best_scores, scores), dim=1)
                merged_ids = torch.cat((best_idx, ix), dim=1)
                keep = min(k, merged.shape[1])
                best_scores, places = torch.topk(merged, keep, dim=1)
                best_idx = merged_ids.gather(1, places)
                del block, sims, scores, ix, merged, merged_ids, places
                if progress and (
                    start == 0 or end == n or (start // chunk_size) % 10 == 0
                ):
                    print(
                        f"    Exact cached-vector search: {end:,}/{n:,} passages",
                        flush=True,
                    )
            return best_scores.cpu().numpy(), best_idx.cpu().numpy()
    if index_file and index_file.exists():
        import faiss

        print("    Opening existing exact FAISS index (CPU).", flush=True)
        index = faiss.read_index(str(index_file))
        if index.ntotal != n or index.d != passage_memmap.shape[1]:
            raise ValueError("Saved FAISS index shape does not match saved embeddings")
        return index.search(queries.astype(np.float32), k)
    print("    No GPU/FAISS index: slow but exact blockwise CPU search.", flush=True)
    best_s = np.empty((nq, 0), np.float32)
    best_i = np.empty((nq, 0), np.int64)
    for start in range(0, n, 5000):
        block = np.asarray(passage_memmap[start : start + 5000], dtype=np.float32)
        sim = queries @ block.T
        kk = min(k, sim.shape[1])
        pick = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(sim, pick, axis=1)
        combined = np.concatenate((best_s, vals), axis=1)
        combined_i = np.concatenate((best_i, pick + start), axis=1)
        kk = min(k, combined.shape[1])
        ix = np.argpartition(-combined, kk - 1, axis=1)[:, :kk]
        best_s = np.take_along_axis(combined, ix, axis=1)
        best_i = np.take_along_axis(combined_i, ix, axis=1)
    order = np.argsort(-best_s, axis=1)
    return np.take_along_axis(best_s, order, axis=1), np.take_along_axis(
        best_i, order, axis=1
    )


def restore_dense_runs(
    p: ProjectPaths, system="S2_me5_base", top_k=100, prefer_gpu=True
):
    if system in QUARANTINED:
        raise ValueError(f"{system} invalid/quarantined")
    if SYSTEMS[system]["type"] not in ("e5", "bge", "qwen"):
        raise ValueError(system)
    pending = missing_clean_requests(p, system)
    if not pending:
        print(f"[{system}] Nothing to regenerate: all 10 clean runs exist.", flush=True)
        return []
    ep = p.embeddings / f"{system}.pool.fp16.npy"
    if not ep.exists():
        raise FileNotFoundError(f"Missing document embedding file {ep}")
    arr = np.load(ep, mmap_mode="r")
    expected_dim = SYSTEMS[system]["dim"]
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"Bad embedding shape: {arr.shape}")
    if not np.isfinite(
        np.asarray(arr[[0, len(arr) // 2, len(arr) - 1]], dtype=np.float32)
    ).all():
        raise ValueError(f"Non-finite cached embeddings for {system}; do not search")
    print(
        f"[{system}] {len(pending)} missing query-language/split runs, saved doc vectors {arr.shape}",
        flush=True,
    )
    docids = _read_pool_doc_ids(p)
    if len(docids) != len(arr):
        raise ValueError("CRITICAL: pool IDs and embedding row count do not match")
    text = []
    qids_by_request = []
    for qf, out, qs in pending:
        ids = list(qs)
        qids_by_request.append(ids)
        text.extend(qs[qid] for qid in ids)
    print(
        f"    Query-embedding only: {len(text)} queries (zero document re-encoding).",
        flush=True,
    )
    enc = QueryEncoder(system)
    vectors = enc.encode(
        text, batch_size=12 if SYSTEMS[system]["type"] == "qwen" else 32
    )
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite query embeddings; stopping")
    del enc
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    scores, indices = _dense_search(
        vectors,
        arr,
        k=top_k,
        prefer_gpu=prefer_gpu,
        index_file=p.indexes / f"{system}.flatip.faiss",
    )
    created = []
    start = 0
    for (qf, out, qs), ids in zip(pending, qids_by_request):
        mapping = {}
        for row_i, qid in enumerate(ids, start):
            mapping[qid] = [
                (docids[int(pos)], float(score))
                for score, pos in zip(scores[row_i], indices[row_i])
                if pos >= 0 and np.isfinite(score)
            ]
        start += len(ids)
        if write_run(out, mapping, system, overwrite=False):
            created.append(out.name)
        print(f"    Wrote {out.name}: {len(mapping)} topics.", flush=True)
    return created


def restore_bm25_runs(p: ProjectPaths, top_k=100):
    system = "S0_bm25"
    pending = missing_clean_requests(p, system)
    if not pending:
        return []
    idx = p.root / "artifacts" / "indexes" / "bm25_pool"
    if not idx.is_dir() or not any(idx.glob("segments*")):
        print(
            f"[S0] Existing Lucene index not found at {idx}; skipping, NOT rebuilding 500k documents.",
            flush=True,
        )
        return []
    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        print(
            "[S0] Pyserini unavailable. Install Java 21 and pip install pyserini, then rerun this cell.",
            flush=True,
        )
        return []
    searcher = LuceneSearcher(str(idx))
    searcher.set_language("hi")
    searcher.set_bm25(k1=0.9, b=0.4)
    created = []
    for source, out, qs in pending:
        result = {
            qid: [(str(h.docid), float(h.score)) for h in searcher.search(q, k=top_k)]
            for qid, q in qs.items()
        }
        if write_run(out, result, system):
            created.append(out.name)
        print(f"    Wrote BM25: {out.name}", flush=True)
    return created


def restore_bgem3_sparse_runs(p: ProjectPaths, top_k=100):
    system = "S5_bgem3_sparse"
    pending = missing_clean_requests(p, system)
    if not pending:
        return []
    sparse = p.embeddings / "S5_bgem3_sparse.pool.csr.npz"
    if not sparse.exists():
        print(
            f"[S5] Saved sparse index absent: {sparse}. Not creating fabricated sparse runs.",
            flush=True,
        )
        return []
    import scipy.sparse as sp
    from FlagEmbedding import BGEM3FlagModel

    print(f"[S5] Reading existing CSR weights: {sparse}", flush=True)
    docs = sp.load_npz(sparse).tocsr()
    docids = _read_pool_doc_ids(p)
    if docs.shape[0] != len(docids):
        raise ValueError("S5 sparse rows do not match pool")
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    created = []
    for source, out, qs in pending:
        texts = list(qs.values())
        ids = list(qs)
        result = {}
        for start in range(0, len(texts), 24):
            out_enc = model.encode(
                texts[start : start + 24],
                batch_size=12,
                max_length=64,
                return_dense=False,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            for local, words in enumerate(out_enc["lexical_weights"]):
                rows = []
                values = []
                for key, weight in words.items():
                    col = int(key)
                    if 0 <= col < docs.shape[1]:
                        rows.append(col)
                        values.append(float(weight))
                qvec = sp.csr_matrix(
                    (values, ([0] * len(rows), rows)),
                    shape=(1, docs.shape[1]),
                    dtype=np.float32,
                )
                sim = (docs @ qvec.T).toarray().ravel()
                n = min(top_k, len(sim))
                pick = np.argpartition(-sim, n - 1)[:n]
                pick = pick[np.argsort(-sim[pick], kind="stable")]
                result[ids[start + local]] = [
                    (docids[int(i)], float(sim[i])) for i in pick
                ]
        if write_run(out, result, system):
            created.append(out.name)
        print(f"    Wrote S5: {out.name}", flush=True)
    del model, docs
    gc.collect()
    return created


def build_safe_rrf(p: ProjectPaths, k=60, top_k=100, systems=None):
    systems = systems or [
        "S1_me5_small",
        "S2_me5_base",
        "S3_me5_large",
        "S4_bgem3_dense",
        "S7_qwen3_embedding",
    ]
    if len(systems) < 2 or any(s not in SYSTEMS or s in QUARANTINED for s in systems):
        raise ValueError("Need at least two registered valid systems")
    label = "F_valid_rrf5"
    wrote = []
    for split in ("dl19", "dl20"):
        for lang in LANGS:
            out = p.runs / f"{lang}.clean.{split}.{label}.run"
            if out.exists():
                continue
            input_files = [p.runs / f"{lang}.clean.{split}.{s}.run" for s in systems]
            if any(not x.exists() for x in input_files):
                print(
                    f"[RRF skip] {lang}/{split}: missing {[x.name for x in input_files if not x.exists()]}",
                    flush=True,
                )
                continue
            rankings = [load_run(x) for x in input_files]
            qids = list(load_queries(p.queries / f"{lang}.clean.{split}.tsv"))
            res = {}
            for qid in qids:
                scores = {}
                for run in rankings:
                    for rank, (did, _) in enumerate(run.get(qid, []), 1):
                        scores[did] = scores.get(did, 0.0) + 1 / (k + rank)
                res[qid] = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            if write_run(out, res, label):
                wrote.append(out.name)
                print(f"    RRF: {out.name}", flush=True)
    p.report.mkdir(parents=True, exist_ok=True)
    (p.report / "rrf_components.json").write_text(
        json.dumps(
            {
                "system": label,
                "components": systems,
                "rrf_k": k,
                "top_k": top_k,
                "S6_excluded": True,
            },
            indent=2,
        )
    )
    return wrote
