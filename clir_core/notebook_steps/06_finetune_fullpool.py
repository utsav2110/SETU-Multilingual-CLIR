# This file runs fine-tuning experiments over the full passage pool.
FT_FULL_NAME = f"{FT_selected}_FULLPOOL" if FT_selected else None
FT_FUSION_NAME = f"F_RRF_S4_{FT_selected}_FULLPOOL" if FT_selected else None
if RUN_FULL_POOL_FT_REENCODE:
    assert (
        FT_selected is not None
    ), "First complete the five-language DL19 candidate checkpoint selection."
    assert torch.cuda.is_available(), "T4 GPU required for full pool encoding."
    if "FT_pool_ids" not in globals():
        FT_pool_ids, FT_candidate_texts, FT_pool_hash = FT.scan_pool(
            FT_P, FT_candidate_ids
        )
    if "FT_query_order" not in globals():
        FT_query_order = FT.encode_specs(FT_specs)
        FT_query_texts = [x[3] for x in FT_query_order]
    adapter_path = FT_P.adapters / FT.ADAPTERS[FT_selected]
    model = FT.E5Model(adapter_path)
    vectors = FT.encode_full_pool(
        FT_P, adapter_path, model, FT_pool_ids, FT_pool_hash, FT_FULL_NAME
    )
    qvectors = model.encode(FT_query_texts, "query", batch_size=32)
    FT.release(model)
    FT.write_full_runs(
        FT_P, FT_specs, FT_query_order, qvectors, FT_pool_ids, vectors, FT_FULL_NAME
    )
    del qvectors, vectors
    FT.fixed_rrf(FT_P, FT_specs, FT.SOURCE, FT_FULL_NAME, FT_FUSION_NAME, k=60)
    print("Exact full-pool FT and fusion runs created.")
else:
    print(
        "Full-pool FT re-encoding disabled. 41,516-document historical FT runs are excluded from this comparison."
    )
if FT_FULL_NAME:
    wanted = [
        FT_P.runs / f"{lang}.clean.{split}.{s}.run"
        for split in FT.SPLITS
        for lang in FT.LANGS
        for s in ["S2_me5_base", FT.SOURCE, FT_FULL_NAME, FT_FUSION_NAME]
    ]
    if all(x.exists() for x in wanted):
        full_report, full_perquery = FT.evaluate_named(
            FT_P,
            FT_qrels_by_split,
            ["S2_me5_base", FT.SOURCE, FT_FULL_NAME, FT_FUSION_NAME],
            write_csv=FT_P.out / "full_pool_5lang_comparison.csv",
        )
        display(
            full_report.pivot_table(
                index=["split", "language"], columns="system", values="ndcg@10"
            ).round(4)
        )
        display(
            FT.significance(full_perquery, FT.SOURCE, FT_FULL_NAME, split="dl20").round(
                4
            )
        )
    else:
        print(
            "Full-pool FT experiments still pending:",
            sum(not x.exists() for x in wanted),
            "missing runs.",
        )
