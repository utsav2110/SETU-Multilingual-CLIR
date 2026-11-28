# This file prints or exports representative multilingual query examples.
EXAMPLE_SYSTEM = "S4_bgem3_dense"
example_requests = []
sample_gallery = []
qrels20 = load_qrels(P.queries / "qrels.dl20.txt")
for lang in LANGS:
    qs = load_queries(P.queries / f"{lang}.clean.dl20.tsv")
    rr = load_run(P.runs / f"{lang}.clean.dl20.{EXAMPLE_SYSTEM}.run")
    pq = per_query({qid: rel for qid, rel in qrels20.items() if qid in qs}, rr)
    candidates = [(qid, s["ndcg@10"]) for qid, s in pq.items() if rr.get(qid)]
    assert len(candidates) >= 2, f"{lang}: need ≥2 S4 judged queries for examples."
    best = max(candidates, key=lambda t: (t[1], t[0]))
    worst = min((x for x in candidates if x[0] != best[0]), key=lambda t: (t[1], t[0]))
    for label, (qid, nscore) in [("strong", best), ("failure_or_low", worst)]:
        example_requests.append((lang, label, qid, qs[qid], nscore, rr[qid][:5]))
needed = {
    did
    for lang, label, qid, query, nscore, ranks in example_requests
    for did, score in ranks
}
texts = selected_passages(P.pool, needed)
assert len(texts) == len(
    needed
), f"{len(needed)-len(texts)} sample documents missing from the original pool."
for lang, label, qid, query, nscore, ranks in example_requests:
    display(
        Markdown(
            f"#### {LANGS[lang]} · {label} example · topic `{qid}` · nDCG@10={nscore:.4f}"
        )
    )
    display(Markdown("**Query:** " + query.replace("|", "\\|")))
    frame = pd.DataFrame(
        [
            {
                "rank": i,
                "doc_id": did,
                "score": float(score),
                "qrel_grade": qrels20[qid].get(did, 0),
                "hindi_passage": texts[did]["hindi_text"][:450],
            }
            for i, (did, score) in enumerate(ranks, 1)
        ]
    )
    display(frame)
    sample_gallery.append(
        {
            "language": lang,
            "case": label,
            "qid": qid,
            "ndcg10": nscore,
            "question": query,
            "passages": frame.to_dict("records"),
        }
    )
(P.report / "five_language_example_gallery.json").write_text(
    json.dumps(sample_gallery, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(
    "Generated:",
    len(sample_gallery),
    "real examples and",
    len(texts),
    "unique passage texts.",
)
