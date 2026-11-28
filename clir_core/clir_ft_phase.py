# This file runs fine-tuning data preparation, adapter training/evaluation, and metric export for CLIR systems.
from __future__ import annotations
import csv
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

LANGS = {
    "hi": "Hindi",
    "en": "English",
    "gu": "Gujarati",
    "bn": "Bengali",
    "kn": "Kannada",
}
SPLITS = {"dl19": 43, "dl20": 54}
ADAPTERS = OrderedDict(
    [
        ("FT_S2_a_hard_neg", "S2_me5_base_a_hard_neg"),
        ("FT_S2_b_graded", "S2_me5_base_b_graded"),
        ("FT_S2_c_margin_mse", "S2_me5_base_c_margin_mse"),
        ("FT_S2_d_augmented", "S2_me5_base_d_augmented"),
    ]
)
BASE_HF = "intfloat/multilingual-e5-base"
SOURCE = "S4_bgem3_dense"
CAND_DEPTH = 100
METRIC_KEYS = ("ndcg@10", "mrr@10", "map@100", "recall@100")


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self):
        return self.root / "artifacts" / "data"

    @property
    def q(self):
        return self.data / "queries"

    @property
    def pool(self):
        return self.data / "pool_500k.tsv"

    @property
    def runs(self):
        return self.root / "artifacts" / "runs"

    @property
    def embs(self):
        return self.root / "artifacts" / "embeddings"

    @property
    def adapters(self):
        return self.root / "artifacts" / "adapters"

    @property
    def out(self):
        return (
            self.root / "artifacts" / "metrics" / "a1_completion" / "ft_five_language"
        )


def read_queries(path):
    result = OrderedDict()
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            fields = line.rstrip("\r\n").split("\t", 1)
            if len(fields) != 2 or not fields[0] or not fields[1]:
                raise ValueError(f"Malformed query TSV {path}:{i}")
            if fields[0] in result:
                raise ValueError(f"Duplicate query ID in {path}: {fields[0]}")
            result[fields[0]] = fields[1]
    return result


def read_qrels(path):
    result = {}
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            fields = line.split()
            if len(fields) < 4:
                raise ValueError(f"Bad qrel row {path}:{i}")
            qid, _, did, rel = fields[:4]
            result.setdefault(qid, {})[did] = int(rel)
    return result


def read_run(path):
    result = {}
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Invalid TREC run row {path}:{i}")
            qid, _, did, rank, score, _ = parts
            if not np.isfinite(float(score)):
                raise ValueError(f"Nonfinite score {path}:{i}")
            result.setdefault(qid, []).append((int(rank), did, float(score)))
    cleaned = {}
    for qid, rows in result.items():
        seen = set()
        ordered = []
        for rank, did, score in sorted(rows, key=lambda r: (r[0], -r[2], r[1])):
            if did not in seen:
                seen.add(did)
                ordered.append((did, score))
        cleaned[qid] = ordered
    return cleaned


def save_run(path, runs, system):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = read_run(path)
        if set(existing) != set(runs):
            raise ValueError(
                f"Existing output has different topics: {path}. Inspect manually, do not overwrite."
            )
        for qid in runs:
            old, new = existing[qid], runs[qid]
            if [d for d, _ in old] != [d for d, _ in new]:
                raise ValueError(
                    f"Existing output ranking differs for {qid}: {path}. Do not reuse stale results."
                )
            if any(abs(o - n) > 2e-4 for (_, o), (_, n) in zip(old, new)):
                raise ValueError(
                    f"Existing output scores differ for {qid}: {path}. Do not reuse stale results."
                )
        return False
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for qid, items in runs.items():
            for rank, (did, score) in enumerate(items, 1):
                f.write(f"{qid} Q0 {did} {rank} {float(score):.8f} {system}\n")
    tmp.replace(path)
    return True


def load_input(p: Paths):
    all_specs = OrderedDict()
    all_candidates = set()
    qrels_by_split = {}
    for split, wanted in SPLITS.items():
        qp = p.q / f"qrels.{split}.txt"
        if not qp.exists():
            raise FileNotFoundError(qp)
        qrels = read_qrels(qp)
        if len(qrels) != wanted:
            raise ValueError(f"{qp}: found {len(qrels)} topics, expected {wanted}")
        qrels_by_split[split] = qrels
        for lang in LANGS:
            qfile = p.q / f"{lang}.clean.{split}.tsv"
            rf = p.runs / f"{lang}.clean.{split}.{SOURCE}.run"
            for path in (qfile, rf):
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing required five-language artifact: {path}"
                    )
            qs = read_queries(qfile)
            run = read_run(rf)
            if set(qs) != set(qrels):
                raise ValueError(f"{qfile} topic IDs do not match {qp}")
            if set(run) != set(qs):
                raise ValueError(
                    f"{rf} missing/unexpected topics: {len(set(run)^set(qs))}"
                )
            candidates = {}
            for qid in qs:
                found = run[qid][:CAND_DEPTH]
                if len(found) < 10:
                    raise ValueError(f"{rf}: {qid} contains fewer than 10 candidates")
                cids = [did for did, _ in found]
                candidates[qid] = cids
                all_candidates.update(cids)
            all_specs[(split, lang)] = {
                "queries": qs,
                "source_run": run,
                "candidates": candidates,
            }
    return all_specs, qrels_by_split, all_candidates


def check_train_leakage(p, qrels_by_split):
    forbidden = set().union(*(set(d) for d in qrels_by_split.values()))
    candidates = [
        p.data / "triplets" / "train_triplets_hi_gu.jsonl",
        p.data / "triplets" / "mined_hard_negatives_with_teacher.jsonl",
    ]
    report = {}
    for src in candidates:
        if not src.exists():
            report[src.name] = "not_available"
            continue
        n = 0
        bad = []
        with src.open(encoding="utf-8") as f:
            for row in f:
                if not row.strip():
                    continue
                d = json.loads(row)
                qid = str(d.get("query_id", d.get("qid", "")))
                n += 1
                if qid in forbidden:
                    bad.append(qid)
        report[src.name] = {"training_rows": n, "overlapping_test_or_dev_ids": len(bad)}
        if bad:
            raise ValueError(f"Training leakage found in {src}: {bad[:8]}")
    return report


def scan_pool(p, candidate_ids):
    ordered = []
    found = {}
    hashids = hashlib.sha256()
    ids = set()
    with p.pool.open(encoding="utf-8", errors="replace") as f:
        for row, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid pool TSV row {row+1}")
            did, txt = parts
            if did in ids:
                raise ValueError(f"Duplicate pool ID: {did}")
            ids.add(did)
            ordered.append(did)
            hashids.update(did.encode("utf8") + b"\n")
            if did in candidate_ids:
                found[did] = {"row": row, "text": txt}
    if set(found) != candidate_ids:
        raise ValueError(
            f"{len(candidate_ids-set(found))} candidate docs absent from pool; IDs: {sorted(candidate_ids-set(found))[:4]}"
        )
    return ordered, found, hashids.hexdigest()


def validate_s2_vectors(p, pool_ids):
    emb = p.embs / "S2_me5_base.pool.fp16.npy"
    if not emb.exists():
        raise FileNotFoundError(f"Missing original saved S2 vectors: {emb}")
    arr = np.load(emb, mmap_mode="r")
    if arr.ndim != 2 or arr.shape != (len(pool_ids), 768):
        raise ValueError(
            f"Original S2 vectors {arr.shape} do not match pool rows={len(pool_ids)} and dim=768"
        )
    samples = np.asarray(
        arr[np.linspace(0, len(arr) - 1, 50, dtype=int)], dtype=np.float32
    )
    if not np.isfinite(samples).all():
        raise ValueError("Original S2 vectors contain invalid numbers")
    norms = np.linalg.norm(samples, axis=1)
    if not np.all((norms > 0.97) & (norms < 1.03)):
        raise ValueError(
            f"Original S2 vectors do not appear L2-normalized, norms {norms[:6]}"
        )
    return arr


def adapter_fingerprint(adapter_dir):
    adapter_dir = Path(adapter_dir)
    cfg = adapter_dir / "adapter_config.json"
    if not cfg.exists():
        raise FileNotFoundError(f"Missing LoRA adapter config: {cfg}")
    weights = [
        x
        for x in adapter_dir.glob("adapter_model.*")
        if x.suffix in (".safetensors", ".bin")
    ]
    if not weights:
        raise FileNotFoundError(f"No adapter_model.safetensors/bin in {adapter_dir}")
    digest = hashlib.sha256(cfg.read_bytes())
    for w in sorted(weights):
        stat = w.stat()
        digest.update(f"{w.name}/{stat.st_size}/{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def encode_specs(specs):
    return [
        (split, lang, qid, query)
        for (split, lang), item in specs.items()
        for qid, query in item["queries"].items()
    ]


class E5Model:
    def __init__(self, adapter_dir=None):
        import torch
        from transformers import AutoTokenizer, AutoModel
        from peft import PeftModel

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Select a Colab T4 GPU runtime. CPU encoding across four adapters is not recommended."
            )
        self.device = "cuda"
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_HF)
        kwargs = {"torch_dtype": torch.float16}
        base = AutoModel.from_pretrained(BASE_HF, **kwargs)
        if adapter_dir is not None:
            base = PeftModel.from_pretrained(base, str(adapter_dir))
        self.model = base.to(self.device).eval()

    def encode(self, texts, kind, batch_size=24):
        import torch
        from torch.nn import functional as F

        if kind not in ("query", "passage"):
            raise ValueError(kind)
        limit = 64 if kind == "query" else 256
        prefix = kind + ": "
        pieces = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = [prefix + str(s) for s in texts[start : start + batch_size]]
                t = self.tokenizer(
                    batch,
                    max_length=limit,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                last = self.model(**t).last_hidden_state
                m = t["attention_mask"].unsqueeze(-1)
                pooled = (last * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
                vec = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
                if not np.isfinite(vec).all():
                    raise ValueError(
                        "Non-finite encoded embeddings; check model and precision"
                    )
                pieces.append(vec.astype(np.float32))
                if start == 0 or (start // batch_size) % 100 == 0:
                    print(
                        f"    {kind}: {min(start+len(batch),len(texts)):,}/{len(texts):,}",
                        flush=True,
                    )
        return (
            np.concatenate(pieces, axis=0)
            if pieces
            else np.empty((0, 768), dtype=np.float32)
        )


def release(model):
    try:
        model.model.to("cpu")
        del model.model
        del model.tokenizer
    except AttributeError:
        pass
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def prepare_cache(cache_path, rows, dims, fingerprint):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    state = cache_path.with_suffix(".state.json")
    if cache_path.exists() != state.exists():
        raise RuntimeError(
            f"Partial cache state at {cache_path}. Inspect or remove only derived cache and state."
        )
    if state.exists():
        meta = json.loads(state.read_text())
        if (
            meta.get("fingerprint") != fingerprint
            or meta.get("rows") != rows
            or meta.get("dims") != dims
        ):
            raise RuntimeError(
                f"Cache fingerprint mismatch: {cache_path}. Never reuse a wrong model/corpus cache."
            )
        arr = np.load(cache_path, mmap_mode="r+")
        if arr.shape != (rows, dims):
            raise ValueError("Cache file shape mismatch")
        if meta.get("complete"):
            ix = np.linspace(0, rows - 1, min(20, rows), dtype=int)
            if not np.isfinite(np.asarray(arr[ix], dtype=np.float32)).all():
                raise ValueError(
                    f"Nonfinite saved vectors in completed cache: {cache_path}"
                )
        return arr, meta, state
    arr = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.float16, shape=(rows, dims)
    )
    meta = {
        "rows": rows,
        "dims": dims,
        "fingerprint": fingerprint,
        "rows_done": 0,
        "complete": False,
    }
    state.write_text(json.dumps(meta, indent=2))
    return arr, meta, state


def update_cache(arr, meta, state, start, values):
    end = start + len(values)
    arr[start:end] = values.astype(np.float16)
    arr.flush()
    meta["rows_done"] = end
    meta["complete"] = end == meta["rows"]
    Path(state).write_text(json.dumps(meta, indent=2))
    print(f'    checkpointed {end:,}/{meta["rows"]:,} document vectors', flush=True)


def encode_candidate_cache(
    p, system, adapter_dir, model, query_ids, doc_texts, pool_hash
):
    fingerprint = hashlib.sha256(
        (
            pool_hash
            + "\n"
            + adapter_fingerprint(adapter_dir)
            + "\n"
            + "\n".join(query_ids)
        ).encode()
    ).hexdigest()
    cache = p.out / "candidate_embeddings" / f"{system}.S4top100.fp16.npy"
    arr, meta, state = prepare_cache(cache, len(query_ids), 768, fingerprint)
    if meta["complete"]:
        print(f"    Reusing verified saved candidate vectors: {cache}")
        return arr
    for start in range(int(meta["rows_done"]), len(query_ids), 512):
        upto = min(start + 512, len(query_ids))
        vectors = model.encode(
            [doc_texts[x] for x in query_ids[start:upto]], "passage", batch_size=24
        )
        update_cache(arr, meta, state, start, vectors)
    return arr


def rank_candidates(
    specs,
    query_order,
    query_embs,
    ordered_doc_ids,
    doc_vectors,
    doc_row_map,
    output_label,
    root,
    top_k=100,
):
    qvecs = {(s, l, q): vec for (s, l, q, _), vec in zip(query_order, query_embs)}
    results = {}
    for (split, lang), item in specs.items():
        path = root / f"{lang}.clean.{split}.{output_label}.run"
        run = {}
        for qid, doclist in item["candidates"].items():
            ix = np.asarray([doc_row_map[d] for d in doclist], dtype=np.int64)
            dvecs = np.asarray(doc_vectors[ix], dtype=np.float32)
            qvec = qvecs[(split, lang, qid)]
            sims = dvecs @ qvec
            if not np.isfinite(sims).all():
                raise ValueError(f"Invalid score for {split}/{lang}/{qid}")
            order = sorted(
                range(len(doclist)), key=lambda pos: (-float(sims[pos]), doclist[pos])
            )
            run[qid] = [(doclist[pos], float(sims[pos])) for pos in order][:top_k]
        save_run(path, run, output_label)
        results[(split, lang)] = run
    return results


def metrics_per_query(qrels, runs):
    out = {}
    for qid, judgements in qrels.items():
        ids = [did for did, _ in runs.get(qid, [])]
        ideal = sorted((max(0, int(r)) for r in judgements.values()), reverse=True)[:10]
        idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
        if idcg <= 0:
            continue
        observed = [max(0, int(judgements.get(d, 0))) for d in ids[:10]]
        dcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(observed))
        rr = next(
            (1 / (j + 1) for j, d in enumerate(ids[:10]) if judgements.get(d, 0) >= 2),
            0.0,
        )
        nrel = sum(1 for r in judgements.values() if r >= 2)
        nfound = 0
        prec = 0.0
        for j, d in enumerate(ids[:100], 1):
            if judgements.get(d, 0) >= 2:
                nfound += 1
                prec += nfound / j
        out[qid] = {
            "ndcg@10": dcg / idcg,
            "mrr@10": rr,
            "map@100": prec / nrel if nrel else 0.0,
            "recall@100": nfound / nrel if nrel else 0.0,
        }
    return out


def evaluate_named(p, original_qrels, system_labels, run_suffix="", write_csv=None):
    records = []
    perq = {}
    for split in SPLITS:
        for lang in LANGS:
            qs = read_queries(p.q / f"{lang}.clean.{split}.tsv")
            qrels = original_qrels[split]
            for label in system_labels:
                rf = p.runs / f"{lang}.clean.{split}.{label}.run"
                if not rf.exists():
                    raise FileNotFoundError(
                        f"{rf} not generated: complete prior phase first"
                    )
                run = read_run(rf)
                if set(run) != set(qs):
                    raise ValueError(f"Incomplete run {rf}")
                pq = metrics_per_query(qrels, run)
                perq[(split, lang, label)] = pq
                vals = {
                    key: float(np.mean([r[key] for r in pq.values()]))
                    for key in METRIC_KEYS
                }
                records.append(
                    {
                        "split": split,
                        "language": lang,
                        "system": label,
                        "topics": len(qs),
                        "topics_evaluated": len(pq),
                        **vals,
                    }
                )
    df = pd.DataFrame.from_records(records)
    if write_csv:
        out = Path(write_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df, perq


def choose_dev(df, labels):
    part = df[(df.split == "dl19") & df.system.isin(labels)]
    if any(
        part.groupby("system")["language"].nunique().reindex(labels, fill_value=0)
        != len(LANGS)
    ):
        raise ValueError(
            "Incomplete five-language DL19 evaluation: cannot choose checkpoint"
        )
    means = part.groupby("system")["ndcg@10"].mean().sort_values(ascending=False)
    return str(means.index[0]), means


def paired_bootstrap(pq, base_pq, samples=3000, seed=42):
    ids = sorted(set(pq) & set(base_pq))
    if not ids:
        raise ValueError("No matching topics")
    dif = np.asarray(
        [pq[q]["ndcg@10"] - base_pq[q]["ndcg@10"] for q in ids], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    boot = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        boot[i] = float(np.mean(dif[rng.integers(0, len(dif), len(dif))]))
    p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    return {
        "topics": len(ids),
        "delta_ndcg@10": float(np.mean(dif)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "bootstrap_p_two_sided": p,
    }


def significance(perq, base, target, split="dl20"):
    rows = []
    for lang in LANGS:
        vals = paired_bootstrap(perq[(split, lang, target)], perq[(split, lang, base)])
        rows.append(
            {"split": split, "language": lang, "base": base, "target": target, **vals}
        )
    return pd.DataFrame(rows)


def encode_full_pool(p, adapter_dir, model, ordered_ids, pool_hash, output_label):
    fingerprint = hashlib.sha256(
        (pool_hash + "\n" + adapter_fingerprint(adapter_dir) + "\n" + BASE_HF).encode()
    ).hexdigest()
    cache = p.out / "full_embeddings" / f"{output_label}.fullpool.fp16.npy"
    arr, meta, state = prepare_cache(cache, len(ordered_ids), 768, fingerprint)
    if meta["complete"]:
        print(f"Full 500k cached vectors verified by metadata: {cache}")
        return arr
    start = int(meta["rows_done"])
    buffer = []
    current = start
    with p.pool.open(encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if idx < start:
                continue
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"Bad pool row {idx}")
            did, txt = parts
            if ordered_ids[idx] != did:
                raise ValueError(f"Pool row misalignment at {idx}")
            buffer.append(txt)
            if len(buffer) == 1024:
                vectors = model.encode(buffer, "passage", batch_size=24)
                update_cache(arr, meta, state, current, vectors)
                current += len(buffer)
                buffer = []
        if buffer:
            vectors = model.encode(buffer, "passage", batch_size=24)
            update_cache(arr, meta, state, current, vectors)
    return arr


def full_exact_search(qvecs, docs, k=100, chunk=12000):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("T4 GPU required for full-pool exact search")
    q = torch.from_numpy(np.asarray(qvecs, dtype=np.float32)).to("cuda")
    top_scores = torch.empty((len(q), 0), device="cuda", dtype=torch.float32)
    top_idx = torch.empty((len(q), 0), device="cuda", dtype=torch.long)
    for start in range(0, len(docs), chunk):
        end = min(start + chunk, len(docs))
        arr = np.asarray(docs[start:end], dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid full document embeddings at {start}")
        d = torch.from_numpy(arr).to("cuda")
        sim = q @ d.T
        scores, places = sim.topk(min(k, sim.shape[1]), dim=1)
        places += start
        merged_s = torch.cat((top_scores, scores), dim=1)
        merged_i = torch.cat((top_idx, places), dim=1)
        top_scores, ix = merged_s.topk(min(k, merged_s.shape[1]), dim=1)
        top_idx = merged_i.gather(1, ix)
        del d, sim, scores, places, merged_s, merged_i, ix
        if start == 0 or end == len(docs) or (start // chunk) % 10 == 0:
            print(
                f"    full-pool exact search: {end:,}/{len(docs):,} documents",
                flush=True,
            )
    return top_scores.cpu().numpy(), top_idx.cpu().numpy()


def write_full_runs(p, specs, qorder, query_emb, all_docids, all_docvecs, system):
    scores, positions = full_exact_search(query_emb, all_docvecs, k=100)
    lookup = {(split, lang, qid): i for i, (split, lang, qid, _) in enumerate(qorder)}
    for (split, lang), item in specs.items():
        run = {}
        for qid in item["queries"]:
            i = lookup[(split, lang, qid)]
            run[qid] = [
                (all_docids[int(ix)], float(score))
                for score, ix in zip(scores[i], positions[i])
                if ix >= 0
            ]
        dest = p.runs / f"{lang}.clean.{split}.{system}.run"
        save_run(dest, run, system)
        print("    wrote", dest.name, flush=True)


def fixed_rrf(p, specs, first, second, label, k=60):
    for (split, lang), item in specs.items():
        a = read_run(p.runs / f"{lang}.clean.{split}.{first}.run")
        b = read_run(p.runs / f"{lang}.clean.{split}.{second}.run")
        out = {}
        for qid in item["queries"]:
            sums = {}
            for run in (a, b):
                for rank, (did, _) in enumerate(run[qid], 1):
                    sums[did] = sums.get(did, 0) + 1 / (k + rank)
            out[qid] = sorted(sums.items(), key=lambda x: (-x[1], x[0]))[:100]
        save_run(p.runs / f"{lang}.clean.{split}.{label}.run", out, label)


def dataframe_for_plot(df, split="dl20"):
    import matplotlib.pyplot as plt

    piece = df[df.split == split]
    pivot = piece.pivot(index="language", columns="system", values="ndcg@10").reindex(
        list(LANGS)
    )
    ax = pivot.plot(kind="bar", figsize=(11, 4.8), rot=0)
    ax.set_ylabel("nDCG@10 (linear gain)")
    ax.set_title(f"{split.upper()} · Hindi passage retrieval (5 query languages)")
    ax.legend(bbox_to_anchor=(1.03, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    return ax
