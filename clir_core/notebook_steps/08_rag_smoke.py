# This file runs a smoke test for RAG retrieval and answer generation.
TEST_QUESTIONS = {
    "en": "What are the benefits of regular exercise?",
    "hi": "नियमित व्यायाम के क्या फायदे हैं?",
    "gu": "નિયમિત કસરત કરવાના શું ફાયદા છે?",
    "bn": "নিয়মিত ব্যায়ামের উপকারিতা কী?",
    "kn": "ನಿಯಮಿತ ವ್ಯಾಯಾಮದ ಪ್ರಯೋಜನಗಳೇನು?",
}


def project_secret(name):
    value = os.environ.get(name)
    if value:
        return value
    if IN_COLAB:
        try:
            from google.colab import userdata

            return userdata.get(name)
        except Exception:
            return None
    return None


def configure_hosted_generation():
    for name in ("LLM_PROVIDER", "GEMINI_MODEL", "GROQ_MODEL", "OPENROUTER_MODEL"):
        if name in globals():
            os.environ[name] = str(globals()[name])
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        value = project_secret(name)
        if value:
            os.environ[name] = value
    from clir_core.rag import provider_chain

    names = [name for name, _, _ in provider_chain()]
    print("Configured hosted providers:", ", ".join(names) or "none (evidence only)")
    return names


if RUN_RAG_SMOKE_TEST:
    if not configure_hosted_generation():
        raise RuntimeError(
            "Configure at least one enabled hosted provider in Colab Secrets."
        )
    from clir_core.rag import RAGService, output_uses_requested_language
    from clir_core.vector_db import VectorStore

    store = VectorStore(P, system=LIVE_SYSTEM)
    service = RAGService(store, rerank=True, system=LIVE_SYSTEM)
    evalrows = []
    P.report.mkdir(parents=True, exist_ok=True)
    try:
        for lang, query in TEST_QUESTIONS.items():
            output = service.answer(query, [])
            present = {str(x["doc_id"]) for x in output["sources"]}
            found = set(str(x) for x in output["cited_doc_ids"])
            evalrows.append(
                {
                    "language": lang,
                    "mode": output["mode"],
                    "answer_language": output["language"],
                    "provider": output.get("generator_provider"),
                    "model": output.get("generator_model"),
                    "script_ok": output_uses_requested_language(output["answer"], lang),
                    "generated_ok": output["mode"] == "llm"
                    and bool(output["answer"].strip())
                    and output["language"] == lang
                    and output_uses_requested_language(output["answer"], lang),
                    "retrieved_sources": len(output["sources"]),
                    "citations_valid": bool(found) and found.issubset(present),
                    "cited_sources": len(found),
                    "ms": output["latency_ms"]["total"],
                    "text": output["answer"][:300],
                }
            )
        frame = pd.DataFrame(evalrows)
        display(frame)
        frame.to_csv(P.report / "rag_5lang_smoke.csv", index=False)
        print(
            f"Generated answers in requested language: {int(frame.generated_ok.sum())}/5"
        )
        print(
            f"Recognized citations present and valid: {int(frame.citations_valid.sum())}/5"
        )
        print(
            "Citation presence is not a factual entailment or answer-correctness measure."
        )
    finally:
        store.close()
        del service, store
        import gc, torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
else:
    print(
        "RAG API test disabled. Previous website results demonstrated functional answers in all five languages; rerun to measure new outputs."
    )
