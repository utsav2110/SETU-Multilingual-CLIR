# This file compares reranking strategies and writes evaluation results.
rr_rows = []
rr_topic = []
rr_stats = []
for split in ("dl19", "dl20"):
    for lang in LANGS:
        item = INPUTS[(split, lang)]
        out, ckpt, meta = derived_paths(split, lang)
        if not out.exists():
            print("[pending]", out.name)
            continue
        before = per_query(item["qrels"], item["runs"])
        newrun = load_run(out)
        after = per_query(item["qrels"], newrun)
        common = sorted(set(before) & set(after))
        assert len(common) == len(
            item["queries"]
        ), f"Incomplete evaluation: {split} {lang}"
        for qid in common:
            first_ids = {did for did, s in item["runs"][qid]}
            second_ids = {did for did, s in newrun[qid]}
            assert first_ids == second_ids, (lang, qid, "candidate set changed")
        row = {
            "split": split,
            "language": lang,
            "topics": len(common),
            "rerank_depth": RERANK_TOP_K,
        }
        for metric in ("ndcg@10", "mrr@10", "map@100", "recall@100"):
            x = np.mean([before[q][metric] for q in common])
            y = np.mean([after[q][metric] for q in common])
            row["s4_" + metric] = x
            row["reranked_" + metric] = y
            row["delta_" + metric] = y - x
        assert abs(row["delta_recall@100"]) < 1e-10, "Recall@100 must be identical."
        rr_rows.append(row)
        if split == "dl20":
            st = paired_bootstrap(
                [after[q]["ndcg@10"] for q in common],
                [before[q]["ndcg@10"] for q in common],
                resamples=3000,
                seed=42,
            )
            rr_stats.append({"language": lang, "topics": len(common), **st})
        for q in common:
            rr_topic.append(
                {
                    "split": split,
                    "language": lang,
                    "qid": q,
                    "before_ndcg@10": before[q]["ndcg@10"],
                    "after_ndcg@10": after[q]["ndcg@10"],
                }
            )
rr_summary = pd.DataFrame(rr_rows)
rr_sig = pd.DataFrame(rr_stats)
if not rr_sig.empty:
    order = np.argsort(rr_sig.two_sided_bootstrap_p.to_numpy())
    adjusted = np.zeros(len(rr_sig))
    prior = 0
    for i, j in enumerate(order):
        prior = max(
            prior, min(1, rr_sig.loc[j, "two_sided_bootstrap_p"] * (len(order) - i))
        )
        adjusted[j] = prior
    rr_sig["holm_adjusted_p"] = adjusted
RERANK_OUT = P.report / "five_language_rerank24"
RERANK_OUT.mkdir(parents=True, exist_ok=True)
if not rr_summary.empty:
    display(rr_summary.round(4))
    rr_summary.to_csv(RERANK_OUT / "s4_vs_rerank24_metrics.csv", index=False)
    pd.DataFrame(rr_topic).to_csv(
        RERANK_OUT / "s4_vs_rerank24_per_topic.csv", index=False
    )
    display(rr_sig.round(5))
    rr_sig.to_csv(RERANK_OUT / "s4_vs_rerank24_significance.csv", index=False)
else:
    print(
        "PENDING: No qrels-verified five-language reranking runs yet. The website smoke test alone is not evidence of nDCG gains."
    )
