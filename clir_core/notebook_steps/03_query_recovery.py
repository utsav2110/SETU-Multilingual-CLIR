# This file recovers and normalizes multilingual queries for the evaluation pipeline.
recovery_manifest = recover_clean_queries(P, allow_download=True, strict=True)
qrows = pd.DataFrame(recovery_manifest)
display(
    qrows[
        [
            "split",
            "language",
            "expected_topics",
            "found_topics",
            "status",
            "expected_script_fraction",
        ]
    ].fillna("—")
)
assert len(qrows) == 10 and set(qrows["status"]) == {
    "READY"
}, "Query recovery incomplete; inspect the table."
for split, expected in [("dl19", 43), ("dl20", 54)]:
    ids = set(load_qrels(P.queries / f"qrels.{split}.txt"))
    assert len(ids) == expected, (split, len(ids))
    for lang in LANGS:
        q = load_queries(P.queries / f"{lang}.clean.{split}.tsv")
        assert set(q) == ids, (lang, split, "topic ID mismatch")
print("PASS: 10 query sets; 5 languages × (DL19 43, DL20 54).")
