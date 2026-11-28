# This file runs ablation studies and analyzes retrieval errors.
from clir_core.artifacts import load_run, load_qrels, load_queries
from clir_core.metrics import per_query

RESEARCH_METRICS_DIR = P.root / "artifacts" / "metrics"
RESEARCH_METRICS_DIR.mkdir(parents=True, exist_ok=True)

ablation_systems = [
    ("BM25 lexical", "S0_bm25"),
    ("E5-base zero-shot", "S2_me5_base"),
    ("BGE-M3 dense", "S4_bgem3_dense"),
    ("Five-dense RRF", "F_valid_rrf5"),
    ("BGE-M3 + CE top24", RERANK_SYSTEM),
]
if FT_FULL_NAME:
    ablation_systems.append(("Fine-tuned E5 (full 500k)", FT_FULL_NAME))
if FT_FUSION_NAME:
    ablation_systems.append(("S4 + FT RRF (full 500k)", FT_FUSION_NAME))

ablation_rows = []
for split in ("dl19", "dl20"):
    judgments = load_qrels(P.queries / f"qrels.{split}.txt")
    for lang in LANGS:
        query_ids = set(load_queries(P.queries / f"{lang}.clean.{split}.tsv"))
        assert query_ids == set(judgments), f"Query/qrel mismatch for {lang} {split}"
        for stage, system in ablation_systems:
            rf = P.runs / f"{lang}.clean.{split}.{system}.run"
            row = {
                "split": split,
                "language": lang,
                "stage": stage,
                "system": system,
                "scope": "curated shared 500k pool",
                "topics": len(query_ids),
                "available": rf.exists(),
            }
            if rf.exists():
                runs = load_run(rf)
                if not query_ids.issubset(runs):
                    row["available"] = False
                    row["note"] = "Incomplete topics in saved run"
                else:
                    scores = per_query(judgments, runs)
                    for metric in ("ndcg@10", "mrr@10", "map@100", "recall@100"):
                        row[metric] = (
                            float(np.mean([v[metric] for v in scores.values()]))
                            if scores
                            else np.nan
                        )
            ablation_rows.append(row)
main_ablation_df = pd.DataFrame(ablation_rows)
main_ablation_df.to_csv(RESEARCH_METRICS_DIR / "main_ablation.csv", index=False)
display(
    main_ablation_df[(main_ablation_df.split == "dl20")]
    .pivot(index="stage", columns="language", values="ndcg@10")
    .round(4)
)
print("Saved main_ablation.csv (NaN means unavailable, not score zero).")

error_rows = []
for split in ("dl19", "dl20"):
    judgments = load_qrels(P.queries / f"qrels.{split}.txt")
    for lang in LANGS:
        queries = load_queries(P.queries / f"{lang}.clean.{split}.tsv")
        before_path = P.runs / f"{lang}.clean.{split}.S4_bgem3_dense.run"
        after_path = P.runs / f"{lang}.clean.{split}.{RERANK_SYSTEM}.run"
        if not before_path.exists() or not after_path.exists():
            continue
        before = load_run(before_path)
        after = load_run(after_path)
        a = per_query(judgments, before)
        b = per_query(judgments, after)
        for qid, text in queries.items():
            if qid not in a or qid not in b:
                continue
            src = [d for d, _ in before.get(qid, [])]
            dst = [d for d, _ in after.get(qid, [])]
            if set(src) != set(dst):
                raise ValueError(f"Candidate mismatch: {split} {lang} {qid}")
            delta = b[qid]["ndcg@10"] - a[qid]["ndcg@10"]
            rel = judgments.get(qid, {})
            relevant_in_candidates = sum(rel.get(d, 0) >= 2 for d in src)
            if relevant_in_candidates == 0:
                failure = "no rel>=2 document among S4 top100 candidates"
            elif delta < -1e-8:
                failure = "reranking loss"
            elif delta > 1e-8:
                failure = "reranking gain"
            else:
                failure = "no nDCG@10 change"
            error_rows.append(
                {
                    "split": split,
                    "language": lang,
                    "qid": qid,
                    "query": text,
                    "category": failure,
                    "s4_ndcg@10": a[qid]["ndcg@10"],
                    "rerank_ndcg@10": b[qid]["ndcg@10"],
                    "delta_ndcg@10": delta,
                    "relevant_in_s4_top100": relevant_in_candidates,
                    "s4_top1_docid": src[0] if src else None,
                    "s4_top1_grade": rel.get(src[0], 0) if src else None,
                    "rerank_top1_docid": dst[0] if dst else None,
                    "rerank_top1_grade": rel.get(dst[0], 0) if dst else None,
                }
            )
error_df = pd.DataFrame(error_rows)
error_df.to_csv(RESEARCH_METRICS_DIR / "error_analysis.csv", index=False)
print("Saved error_analysis.csv. DL20 largest losses (investigate these manually):")
display(
    error_df[error_df.split == "dl20"]
    .sort_values("delta_ndcg@10")
    .head(12)[
        [
            "language",
            "qid",
            "query",
            "category",
            "delta_ndcg@10",
            "s4_top1_docid",
            "rerank_top1_docid",
        ]
    ]
)
