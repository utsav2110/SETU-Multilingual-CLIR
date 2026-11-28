# This file implements and evaluates optional lexical reciprocal-rank-fusion retrieval.
if RESTORE_OPTIONAL_BM25_AND_SPARSE:
    import importlib.util as _importutil, subprocess as _subp, sys as _sys

    if _importutil.find_spec("pyserini") is None:
        _subp.check_call([_sys.executable, "-m", "pip", "install", "-q", "pyserini"])
if RESTORE_OPTIONAL_BM25_AND_SPARSE:
    print("BM25 restored:", restore_bm25_runs(P, top_k=100))
    print("BGE-M3 sparse restored:", restore_bgem3_sparse_runs(P, top_k=100))
else:
    print(
        "Optional BM25/S5 restoration disabled; existing runs will still be evaluated."
    )
created_rrf = build_safe_rrf(P, k=60, top_k=100, systems=DENSE_SYSTEMS)
print("New RRF run files:", len(created_rrf))
assert all(
    (P.runs / f"{lang}.clean.{split}.S4_bgem3_dense.run").exists()
    for split in ("dl19", "dl20")
    for lang in LANGS
), "S4 five-language runs required for reranker and fine tuning."
