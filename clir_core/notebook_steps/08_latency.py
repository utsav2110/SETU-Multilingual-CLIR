# This file measures retrieval and RAG latency for performance reporting.
if RUN_PRIORITY3_LATENCY:
    from clir_core.rag import RAGService
    from clir_core.vector_db import VectorStore
    from clir_core.encoder import QueryEncoder

    qlat = {
        "en": "What are the benefits of regular exercise?",
        "hi": "नियमित व्यायाम के क्या फायदे हैं?",
        "gu": "નિયમિત કસરત કરવાના શું ફાયદા છે?",
        "bn": "নিয়মিত ব্যায়ামের উপকারিতা কী?",
        "kn": "ನಿಯಮಿತ ವ್ಯಾಯಾಮದ ಪ್ರಯೋಜನಗಳೇನು?",
    }
    store = VectorStore(P, system=LIVE_SYSTEM)
    shared_encoder = QueryEncoder(LIVE_SYSTEM)
    plain = RAGService(store, encoder=shared_encoder, rerank=False, system=LIVE_SYSTEM)
    two_stage = RAGService(
        store, encoder=shared_encoder, rerank=True, system=LIVE_SYSTEM
    )
    records = []
    try:
        plain.answer(qlat["en"], [], api_key="")
        two_stage.answer(qlat["en"], [], api_key="")
        for mode, svc in (("S4 Qdrant", plain), ("S4 Qdrant + CE", two_stage)):
            for trial in range(3):
                for lang, question in qlat.items():
                    out = svc.answer(question, [], api_key="")
                    records.append(
                        {
                            "mode": mode,
                            "language": lang,
                            "trial": trial + 1,
                            "retrieval_ms": out["latency_ms"]["retrieval"],
                            "rerank_ms": out["latency_ms"]["rerank"],
                            "total_ms_excluding_Gemini": out["latency_ms"]["total"],
                            "query_scope": "same five questions; warmed model and Qdrant",
                        }
                    )
    finally:
        store.close()
    latency_df = pd.DataFrame(records)
    latency_df.to_csv(RESEARCH_METRICS_DIR / "latency_stats.csv", index=False)
    display(
        latency_df.groupby("mode")[
            ["retrieval_ms", "rerank_ms", "total_ms_excluding_Gemini"]
        ]
        .median()
        .round(1)
    )
    print(
        "Saved latency_stats.csv (latency includes backend overhead, excludes Gemini)."
    )
else:
    path = RESEARCH_METRICS_DIR / "latency_stats.csv"
    if path.exists():
        print("Reusing saved warmed latency measurements:", path)
        display(
            pd.read_csv(path)
            .groupby("mode")[["retrieval_ms", "rerank_ms", "total_ms_excluding_Gemini"]]
            .median()
            .round(1)
        )
    else:
        print("Latency not yet available; enable RUN_PRIORITY3_LATENCY=True to run it.")
