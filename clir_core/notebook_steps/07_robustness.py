# This file tests retrieval robustness across queries and multilingual variants.
ROBUST_FORMS = ("roman_synth", "roman_noisy_synth")

if RUN_PRIORITY3_ROBUSTNESS:
    import importlib.util, subprocess, sys, re
    from clir_core.encoder import QueryEncoder
    from clir_core.restore_multilingual import _dense_search
    from clir_core.artifacts import write_run

    if importlib.util.find_spec("indic_transliteration") is None:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "indic-transliteration"]
        )
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    scripts = {
        "hi": sanscript.DEVANAGARI,
        "gu": sanscript.GUJARATI,
        "bn": sanscript.BENGALI,
        "kn": sanscript.KANNADA,
    }
    rng = np.random.default_rng(42)
    variant_dir = P.data / "variants"
    variant_dir.mkdir(parents=True, exist_ok=True)

    def romanize(query, lang):
        v = transliterate(query, scripts[lang], sanscript.ITRANS).lower()
        v = v.replace("aa", "a").replace("ii", "i").replace("uu", "u")
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ?,.-]", " ", v)).strip()

    def noisy(roman):
        words = roman.split()
        for j, w in enumerate(words):
            if j % 2 == 0 and len(w) >= 5:
                words[j] = w[:1] + re.sub("[aeiou]", "", w[1:-1], count=1) + w[-1:]
        return " ".join(words)

    specs = []
    for split in ("dl19", "dl20"):
        refs = load_qrels(P.queries / f"qrels.{split}.txt")
        for lang in scripts:
            clean = load_queries(P.queries / f"{lang}.clean.{split}.tsv")
            if set(clean) != set(refs):
                raise ValueError(f"Mismatched topic IDs: {lang}/{split}")
            roman = {qid: romanize(text, lang) for qid, text in clean.items()}
            noise = {qid: noisy(text) for qid, text in roman.items()}
            for form, queries in (("roman_synth", roman), ("roman_noisy_synth", noise)):
                if any(not text or text == clean[qid] for qid, text in queries.items()):
                    raise ValueError(
                        f"Variant missing/unchanged for {lang} {split} {form}"
                    )
                path = variant_dir / f"{lang}.{form}.{split}.tsv"
                if path.exists():
                    saved = load_queries(path)
                    if saved != queries:
                        raise RuntimeError(f"Existing variant differs; inspect {path}")
                else:
                    with path.open("w", encoding="utf8") as f:
                        for qid, text in queries.items():
                            f.write(f"{qid}\t{text}\n")
                runpath = P.runs / f"{lang}.{form}.{split}.S4_bgem3_dense.run"
                specs.append((split, lang, form, queries, runpath))
    missing = [s for s in specs if not s[-1].exists()]
    if missing:
        if not torch.cuda.is_available():
            raise RuntimeError("Enable Colab GPU for efficient exact search")
        texts = [q for split, lang, form, qs, path in missing for q in qs.values()]
        encoder = QueryEncoder("S4_bgem3_dense")
        v = encoder.encode(texts, batch_size=16)
        del encoder
        docmem = np.load(P.embeddings / "S4_bgem3_dense.pool.fp16.npy", mmap_mode="r")
        scores, indices = _dense_search(v, docmem, k=100, prefer_gpu=True)
        docids = [did for _, did, _ in iter_pool(P.pool)]
        assert len(docids) == len(docmem) == 500000
        offset = 0
        for split, lang, form, qs, path in missing:
            result = {}
            for qid in qs:
                result[qid] = [
                    (docids[int(ix)], float(sc))
                    for sc, ix in zip(scores[offset], indices[offset])
                    if ix >= 0 and np.isfinite(sc)
                ]
                offset += 1
            write_run(path, result, "S4_bgem3_dense", overwrite=False)
            print("Saved variant run:", path.name)
    rows = []
    for split, lang, form, qs, path in specs:
        refs = load_qrels(P.queries / f"qrels.{split}.txt")
        clean = per_query(
            refs, load_run(P.runs / f"{lang}.clean.{split}.S4_bgem3_dense.run")
        )
        test = per_query(refs, load_run(path))
        common = set(clean) & set(test)
        if len(common) != len(qs):
            raise ValueError(f"Incomplete variant scores {lang} {split} {form}")
        row = {
            "split": split,
            "language": lang,
            "variant": form,
            "topics": len(common),
            "scope": "synthetic only, exact S4 shared 500k pool",
        }
        for metric in ("ndcg@10", "mrr@10", "map@100", "recall@100"):
            row["clean_" + metric] = float(np.mean([clean[q][metric] for q in common]))
            row["variant_" + metric] = float(np.mean([test[q][metric] for q in common]))
            row["drop_" + metric] = row["clean_" + metric] - row["variant_" + metric]
        rows.append(row)
    robustness_df = pd.DataFrame(rows)
    robustness_df.to_csv(RESEARCH_METRICS_DIR / "robustness_analysis.csv", index=False)
    display(
        robustness_df[
            [
                "split",
                "language",
                "variant",
                "topics",
                "clean_ndcg@10",
                "variant_ndcg@10",
                "drop_ndcg@10",
            ]
        ].round(4)
    )
    print("Saved robustness_analysis.csv; no ASR or human-gold codemixed claims made.")
else:
    path = RESEARCH_METRICS_DIR / "robustness_analysis.csv"
    if path.exists():
        print("Reusing corrected synthetic-robustness experiment:", path)
        old = pd.read_csv(path)
        display(
            old[
                [
                    "split",
                    "language",
                    "variant",
                    "topics",
                    "clean_ndcg@10",
                    "variant_ndcg@10",
                    "drop_ndcg@10",
                ]
            ].round(4)
        )
    else:
        print(
            "Synthetic robustness not yet available; enable RUN_PRIORITY3_ROBUSTNESS=True to run it."
        )
