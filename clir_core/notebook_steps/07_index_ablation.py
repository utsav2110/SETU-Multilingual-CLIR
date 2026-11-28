# This file compares retrieval performance across index configurations.
INDEX_ABLATION_DOCS = (
    40000
)
INDEX_ABLATION_QUERIES_PER_LANG = 6

if RUN_PRIORITY3_INDEX_ABLATION:
    import faiss, tempfile, time
    from clir_core.encoder import QueryEncoder

    source = np.load(P.embeddings / "S4_bgem3_dense.pool.fp16.npy", mmap_mode="r")
    rng = np.random.default_rng(42)
    chosen = np.sort(
        rng.choice(
            len(source), size=min(INDEX_ABLATION_DOCS, len(source)), replace=False
        )
    )
    x = np.asarray(source[chosen], dtype=np.float32).copy()
    if not np.isfinite(x).all():
        raise RuntimeError("Nonfinite document vectors")
    faiss.normalize_L2(x)
    texts = []
    for lg in LANGS:
        q = load_queries(P.queries / f"{lg}.clean.dl19.tsv")
        texts.extend(list(q.values())[:INDEX_ABLATION_QUERIES_PER_LANG])
    encoder = QueryEncoder("S4_bgem3_dense")
    qvec = encoder.encode(texts, batch_size=16).astype(np.float32)
    del encoder
    faiss.normalize_L2(qvec)
    d = x.shape[1]
    topk = 10

    def test_index(idx, label, exact_ids=None):
        idx.search(qvec[:1], topk)
        times = []
        ranks = []
        for one in qvec:
            tic = time.perf_counter()
            _, ii = idx.search(one.reshape(1, -1), topk)
            times.append((time.perf_counter() - tic) * 1000)
            ranks.append(ii[0])
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "index.faiss"
            faiss.write_index(idx, str(f))
            size_mb = f.stat().st_size / (1024 * 1024)
        recalls = []
        if exact_ids is not None:
            for got, gold in zip(ranks, exact_ids):
                recalls.append(len(set(map(int, got)) & set(map(int, gold))) / topk)
        return {
            "index": label,
            "sample_rows": len(x),
            "topics": len(qvec),
            "recall_at_10_vs_FlatIP": np.mean(recalls) if recalls else 1.0,
            "p50_search_ms": float(np.median(times)),
            "p95_search_ms": float(np.percentile(times, 95)),
            "serialized_size_mb": float(size_mb),
        }, ranks

    flat = faiss.IndexFlatIP(d)
    flat.add(x)
    flat_row, flat_ids = test_index(flat, "FlatIP exact")
    del flat
    hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    hnsw.hnsw.efSearch = 64
    hnsw.add(x)
    h_row, _ = test_index(hnsw, "HNSW M32 efSearch64", flat_ids)
    del hnsw
    ivf = faiss.IndexIVFPQ(
        faiss.IndexFlatIP(d), d, 128, 16, 8, faiss.METRIC_INNER_PRODUCT
    )
    ivf.train(x[rng.choice(len(x), size=min(len(x), 12000), replace=False)])
    ivf.add(x)
    ivf.nprobe = 16
    pq_row, _ = test_index(ivf, "IVFPQ nlist128 nprobe16 m16", flat_ids)
    del ivf, x
    index_df = pd.DataFrame([flat_row, h_row, pq_row])
    index_df.to_csv(RESEARCH_METRICS_DIR / "index_ablation.csv", index=False)
    display(index_df.round(4))
    print("Saved index_ablation.csv")
else:
    path = RESEARCH_METRICS_DIR / "index_ablation.csv"
    if path.exists():
        print("Reusing saved index-ablation experiment:", path)
        display(pd.read_csv(path).round(4))
    else:
        print(
            "Index ablation not yet available; enable RUN_PRIORITY3_INDEX_ABLATION=True to run it."
        )
