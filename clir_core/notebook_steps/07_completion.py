# This file completes artifact generation and finalizes project outputs.
coverage_rows = []
for system in [*CORE_SYSTEMS, RERANK_SYSTEM, *list(FT_RUNS.values())]:
    for split in ("dl19", "dl20"):
        for lang in LANGS:
            f = P.runs / f"{lang}.clean.{split}.{system}.run"
            observed = len(load_run(f)) if f.exists() else 0
            expected = 43 if split == "dl19" else 54
            coverage_rows.append(
                {
                    "system": system,
                    "split": split,
                    "language": lang,
                    "topics": observed,
                    "expected": expected,
                    "complete": observed == expected,
                }
            )
coverage_df = pd.DataFrame(coverage_rows)
summary_completion = coverage_df.groupby("system").agg(
    groups_complete=("complete", "sum"), groups_required=("complete", "size")
)
display(summary_completion)
missing_core = coverage_df[
    (
        coverage_df.system.isin(
            ["S2_me5_base", "S3_me5_large", "S4_bgem3_dense", "F_valid_rrf5"]
        )
    )
    & (~coverage_df.complete)
]
assert (
    missing_core.empty
), "Core benchmark has missing run coverage. See coverage table."
status_path = P.report / "final_submission_manifest.json"
manifest_status = {
    "project": "SETU Hindi passage cross-lingual retrieval + multilingual RAG",
    "active_languages": list(LANGS),
    "splits": {"dl19": 43, "dl20": 54},
    "dev_selected_baseline": dev_baseline,
    "excluded_invalid_system": "S6",
    "reranking_groups_complete": int(
        coverage_df[coverage_df.system == RERANK_SYSTEM].complete.sum()
    ),
    "fine_tuned_candidate_runs_complete": int(
        coverage_df[coverage_df.system.isin(FT_RUNS.values())].complete.sum()
    ),
    "fine_tuned_selected_on_dl19": FT_selected,
    "full_pool_fine_tuned": bool(
        FT_FULL_NAME
        and all(
            (P.runs / f"{lg}.clean.{sp}.{FT_FULL_NAME}.run").exists()
            for lg in LANGS
            for sp in ("dl19", "dl20")
        )
    ),
    "shared_pool_scope": "500k curated passages, not 8.84m full corpus",
    "rerank_candidate_limit": 24,
    "fine_tuned_candidate_limit": 100,
    "metrics": "linear nDCG@10, rel>=2 binary MRR@10/MAP@100/Recall@100",
}
status_path.parent.mkdir(parents=True, exist_ok=True)
status_path.write_text(
    json.dumps(manifest_status, indent=2, ensure_ascii=False), encoding="utf8"
)
print("Saved:", status_path)
