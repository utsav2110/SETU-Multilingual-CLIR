# This file evaluates multilingual retrieval runs and writes aggregate metric reports.
metrics_df, dev_baseline, significance_df = export_evaluation(P)
assert not metrics_df.empty, "No runs to evaluate."
print("Dev-selected full-coverage baseline:", dev_baseline)
assert (
    dev_baseline is not None
), "No valid five-language DL19 baseline; review missing run files."
CORE_SYSTEMS = [
    "S0_bm25",
    "S1_me5_small",
    "S2_me5_base",
    "S3_me5_large",
    "S4_bgem3_dense",
    "S5_bgem3_sparse",
    "S7_qwen3_embedding",
    "F_valid_rrf5",
]
core_metrics = metrics_df[
    (metrics_df.form == "clean") & metrics_df.system.isin(CORE_SYSTEMS)
].copy()
for split in ("dl19", "dl20"):
    display(Markdown("### " + split.upper() + " · shared-pool nDCG@10"))
    table = (
        core_metrics[core_metrics.split == split]
        .pivot(index="system", columns="language", values="ndcg@10")
        .reindex(columns=list(LANGS))
    )
    display(table.round(4).style.format(na_rep="—"))
    display(Markdown("**Other measures — " + split.upper() + "**"))
    display(
        core_metrics[core_metrics.split == split][
            [
                "language",
                "system",
                "ndcg@10",
                "mrr@10",
                "map@100",
                "recall@100",
                "queries_with_results",
            ]
        ]
        .round(4)
        .sort_values(["language", "ndcg@10"], ascending=[True, False])
        .head(28)
    )
print("Saved:", P.report / "all_five_languages_metrics.csv")
