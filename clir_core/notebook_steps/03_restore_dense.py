# This file restores dense retrieval artifacts and validates saved embedding searches.
DENSE_SYSTEMS = [
    "S1_me5_small",
    "S2_me5_base",
    "S3_me5_large",
    "S4_bgem3_dense",
    "S7_qwen3_embedding",
]
if RESTORE_MISSING_DENSE_RUNS:
    for model_name in DENSE_SYSTEMS:
        needed = [
            (split, lang)
            for split in ("dl19", "dl20")
            for lang in LANGS
            if not (P.runs / f"{lang}.clean.{split}.{model_name}.run").exists()
        ]
        if not needed:
            print("[skip] All 10 TREC runs exist for", model_name)
        else:
            print("[restore]", model_name, "missing groups=", needed)
            restore_dense_runs(
                P, system=model_name, top_k=100, prefer_gpu=torch.cuda.is_available()
            )
else:
    print(
        "Run restoration disabled. Missing systems remain absent from evaluation; no invented zeros."
    )
