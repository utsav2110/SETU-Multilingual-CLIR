# This file provides shared helper functions for reranking experiments.
CHECKPOINT_DIR = P.report / "rerank_checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def derived_paths(split, lang):
    output = P.runs / f"{lang}.clean.{split}.{RERANK_SYSTEM}.run"
    ckpt = CHECKPOINT_DIR / f"{lang}.{split}.{RERANK_SYSTEM}.jsonl"
    meta = CHECKPOINT_DIR / f"{lang}.{split}.{RERANK_SYSTEM}.meta.json"
    return output, ckpt, meta


def cfg_for(split, lang):
    src = INPUTS[(split, lang)]["run_path"]
    stat = src.stat()
    return {
        "split": split,
        "language": lang,
        "first_stage": FIRST_STAGE,
        "reranker": RERANKER_HF_ID,
        "rerank_depth": RERANK_TOP_K,
        "cross_encoder_max_length": CE_MAX_LENGTH,
        "source_run_file": str(src),
        "source_run_bytes": stat.st_size,
        "source_run_mtime_ns": stat.st_mtime_ns,
        "all_candidates_retained": True,
        "trec_score_definition": "descending rank proxy, not raw cross-encoder score",
    }


def read_checkpoint(path):
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "qid" in x and "ranked_ids" in x:
                result[str(x["qid"])] = x
    return result


def rerank_one_language(split, lang):
    inp = INPUTS[(split, lang)]
    out, ckpt, meta = derived_paths(split, lang)
    expected = cfg_for(split, lang)
    if FORCE_RERANK:
        for pth in (out, ckpt, meta):
            if pth.exists():
                pth.unlink()
    if meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved != expected:
            raise RuntimeError(
                f"Checkpoint configuration/source changed: {meta}. Inspect before choosing FORCE_RERANK=True."
            )
    else:
        if ckpt.exists() or out.exists():
            raise RuntimeError(
                f"Derived output exists without a matching manifest: {out}. Inspect before overwriting."
            )
        meta.write_text(json.dumps(expected, indent=2), encoding="utf-8")

    if ckpt.exists():
        with ckpt.open("rb+") as raw:
            existing = raw.read()
            if existing and not existing.endswith(b"\n"):
                raw.seek(existing.rfind(b"\n") + 1)
                raw.truncate()
    done = read_checkpoint(ckpt)
    qids = list(inp["queries"])
    to_run = [qid for qid in qids if qid not in done]
    print(
        f"{lang.upper()} {split}: {len(done)}/{len(qids)} topics already checkpointed; {len(to_run)} remaining",
        flush=True,
    )
    tic = time.perf_counter()

    with ckpt.open("a", encoding="utf-8") as f:
        for offset in range(0, len(to_run), QUERY_BATCH):
            group = to_run[offset : offset + QUERY_BATCH]
            pairs = []
            positions = {}
            for qid in group:
                docs = inp["runs"][qid][:RERANK_TOP_K]
                positions[qid] = []
                for did, old_score in docs:
                    positions[qid].append((did, len(pairs)))
                    pairs.append((inp["queries"][qid], passages[did]["hindi_text"]))
            if pairs:
                scores = np.asarray(
                    ce.predict(
                        pairs,
                        batch_size=BATCH_SIZE,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    ),
                    dtype=float,
                ).reshape(-1)
                if len(scores) != len(pairs) or not np.all(np.isfinite(scores)):
                    raise RuntimeError(
                        f"Invalid reranker output in {lang}/{split}: {len(scores)} scores for {len(pairs)} pairs"
                    )
            else:
                scores = np.array([], dtype=float)
            for qid in group:
                original = [did for did, _ in inp["runs"][qid]]
                head = positions[qid]
                scored = {did: float(scores[ix]) for did, ix in head}
                top = sorted([did for did, _ in head], key=lambda did: -scored[did])
                tail = original[len(head) :]
                ranked = top + tail
                if len(ranked) != len(original) or set(ranked) != set(original):
                    raise RuntimeError(
                        f"Candidate-set invariance violated: {lang}/{split}/{qid}"
                    )
                item = {"qid": qid, "ranked_ids": ranked, "top24_ce_scores": scored}
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                done[qid] = item
            f.flush()
            print(
                f"  {lang} {split}: {len(done)}/{len(qids)} topics checkpointed | {time.perf_counter()-tic:.1f}s",
                flush=True,
            )

    if len(done) != len(qids):
        raise RuntimeError(f"Incomplete rerank: {len(done)}/{len(qids)} topics")
    new_run = {}
    for qid in qids:
        ranked = done[qid]["ranked_ids"]
        original = [did for did, _ in inp["runs"][qid]]
        if len(ranked) != len(original) or set(ranked) != set(original):
            raise RuntimeError(
                f"Stale/mismatched checkpoint for {qid}: compare source run before proceeding"
            )
        new_run[qid] = [(did, float(len(ranked) - i)) for i, did in enumerate(ranked)]
    if out.exists():
        out.unlink()
    write_run(out, new_run, RERANK_SYSTEM, overwrite=False)
    print("Saved:", out, flush=True)
    return out
