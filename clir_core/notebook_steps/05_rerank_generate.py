# This file generates reranking inputs and candidate documents.
required_rr = [
    P.runs / f"{lang}.clean.{split}.{RERANK_SYSTEM}.run"
    for split in ("dl19", "dl20")
    for lang in LANGS
]
if RUN_MISSING_RERANK_EVAL:
    missing_rr = [x for x in required_rr if not x.exists()]
    if missing_rr:
        if not torch.cuda.is_available():
            print(
                "PENDING: no GPU. Enable a Colab T4 to generate missing reranking runs."
            )
        else:
            from sentence_transformers import CrossEncoder

            print("Loading Hindi passages needed for top-24 reranking...")
            passages = selected_passages(P.pool, needed_docids)
            assert (
                set(passages) == needed_docids
            ), "Some candidate IDs are not in the source pool."
            tic = time.perf_counter()
            ce = CrossEncoder(RERANKER_HF_ID, max_length=CE_MAX_LENGTH, device="cuda")
            print(f"Cross-encoder ready in {time.perf_counter()-tic:.1f}s")
            for split in ("dl19", "dl20"):
                for lang in LANGS:
                    rerank_one_language(split, lang)
            del ce, passages
            import gc

            gc.collect()
            torch.cuda.empty_cache()
    else:
        print("[skip] All ten reranker run files already exist.")
else:
    print(
        "Reranker computation disabled. Existing run files (if present) will still be evaluated."
    )
print("Reranker files present:", sum(x.exists() for x in required_rr), "/ 10")
