# This file prepares candidate fine-tuning datasets and adapter configurations.
FT_S2_C100 = "S2_base_S4C100"
FT_RUNS = {m: f"{m}_S4C100" for m in FT.ADAPTERS}
required_ft = [
    FT_P.runs / f"{lang}.clean.{split}.{label}.run"
    for split in FT.SPLITS
    for lang in FT.LANGS
    for label in [FT_S2_C100, *FT_RUNS.values()]
]
if RUN_MISSING_FT_CANDIDATE_EVAL and any(not p.exists() for p in required_ft):
    if not torch.cuda.is_available():
        print("PENDING: GPU required. Select a T4 to evaluate four LoRA adapters.")
    elif not all(d["adapter_verified"] for d in adapter_rows):
        print(
            "PENDING: one or more saved LoRA adapter directories is missing; inspect table above."
        )
    else:
        FT_pool_ids, FT_candidate_texts, FT_pool_hash = FT.scan_pool(
            FT_P, FT_candidate_ids
        )
        FT_s2_vectors = FT.validate_s2_vectors(FT_P, FT_pool_ids)
        FT_rows = {did: FT_candidate_texts[did]["row"] for did in FT_candidate_ids}
        FT_docids = sorted(FT_candidate_ids, key=lambda did: FT_rows[did])
        FT_docmap = {did: i for i, did in enumerate(FT_docids)}
        FT_query_order = FT.encode_specs(FT_specs)
        FT_query_texts = [x[3] for x in FT_query_order]
        base_need = [
            FT_P.runs / f"{lang}.clean.{split}.{FT_S2_C100}.run"
            for split in FT.SPLITS
            for lang in FT.LANGS
        ]
        if any(not x.exists() for x in base_need):
            encoder = FT.E5Model()
            z = encoder.encode(FT_query_texts, "query", batch_size=32)
            FT.rank_candidates(
                FT_specs,
                FT_query_order,
                z,
                FT_pool_ids,
                FT_s2_vectors,
                FT_rows,
                FT_S2_C100,
                FT_P.runs,
            )
            FT.release(encoder)
            del z
        for model, dirname in FT.ADAPTERS.items():
            label = FT_RUNS[model]
            needed = [
                FT_P.runs / f"{lang}.clean.{split}.{label}.run"
                for split in FT.SPLITS
                for lang in FT.LANGS
            ]
            if all(x.exists() for x in needed):
                print("[skip]", label)
                continue
            print("Evaluating", label)
            encoder = FT.E5Model(FT_P.adapters / dirname)
            z_docs = FT.encode_candidate_cache(
                FT_P,
                model,
                FT_P.adapters / dirname,
                encoder,
                FT_docids,
                {did: FT_candidate_texts[did]["text"] for did in FT_docids},
                FT_pool_hash,
            )
            z_queries = encoder.encode(FT_query_texts, "query", batch_size=32)
            FT.rank_candidates(
                FT_specs,
                FT_query_order,
                z_queries,
                FT_docids,
                z_docs,
                FT_docmap,
                label,
                FT_P.runs,
            )
            del z_docs, z_queries
            FT.release(encoder)
        print("Completed candidate-constrained five-language FT scoring.")
else:
    print("Existing candidate-run files will be evaluated; no FT model loaded.")
print(
    "Candidate FT run availability:",
    sum(x.exists() for x in required_ft),
    "/",
    len(required_ft),
)
