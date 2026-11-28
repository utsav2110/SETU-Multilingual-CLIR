# This file audits source data, embeddings, indexes, and retrieval artifacts.
query_audit, run_audit, embedding_audit = write_audit_reports(P)
display(query_audit[["language", "split", "topics", "missing_native_script"]])
display(
    embedding_audit[
        ["system", "exists", "rows", "dims", "finite_fraction", "dim_valid"]
    ]
)
assert query_audit["topics"].notna().all()
assert (
    embedding_audit.loc[
        embedding_audit.system == "S4_bgem3_dense", "finite_fraction"
    ].iloc[0]
    == 1.0
)
print("Initial run coverage (before optional restoration):")
display(
    run_audit.pivot_table(
        index=["split", "language"], columns="system", values="exists", aggfunc="first"
    )
)
