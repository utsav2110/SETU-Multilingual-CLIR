# This file sets up reranking models and experiment dependencies.
from collections import defaultdict

RERANKER_HF_ID = "BAAI/bge-reranker-v2-m3"
FIRST_STAGE = "S4_bgem3_dense"
RERANK_TOP_K = 24
CE_MAX_LENGTH = 320
BATCH_SIZE = 16
QUERY_BATCH = 8
FORCE_RERANK = False
RERANK_SYSTEM = "K1_bge_v2m3_top24"
CHECKPOINT_DIR = P.report / "rerank_checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
INPUTS = {}
needed_docids = set()
for split in ("dl19", "dl20"):
    all_qrels = load_qrels(P.queries / f"qrels.{split}.txt")
    for lang in LANGS:
        qf = P.queries / f"{lang}.clean.{split}.tsv"
        rf = P.runs / f"{lang}.clean.{split}.{FIRST_STAGE}.run"
        if not qf.exists() or not rf.exists():
            raise FileNotFoundError(f"Reranking requires both files: {qf}, {rf}")
        qs = load_queries(qf)
        rr = load_run(rf)
        assert (
            set(qs) == set(all_qrels) == set(rr)
        ), f"Invalid topic alignment: {lang} {split}"
        INPUTS[(split, lang)] = {
            "queries": qs,
            "runs": rr,
            "qrels": all_qrels,
            "run_path": rf,
        }
        for qid in qs:
            needed_docids.update(d for d, s in rr[qid][:RERANK_TOP_K])
print(
    "Reranking candidates:",
    len(needed_docids),
    "unique Hindi passages; 10 language/split groups.",
)
