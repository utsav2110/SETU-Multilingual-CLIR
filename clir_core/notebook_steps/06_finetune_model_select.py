# This file selects the best fine-tuned model from candidate experiments.
FT_candidate_report = pd.DataFrame()
FT_selected = None
missing_ft = [p for p in required_ft if not p.exists()]
if missing_ft:
    print(
        "PENDING FT evaluation:",
        len(missing_ft),
        "candidate-constrained run files missing.",
    )
    for file in missing_ft[:15]:
        print("  ", file.name)
else:
    ft_labels = [FT.SOURCE, FT_S2_C100, *FT_RUNS.values()]
    FT_candidate_report, FT_candidate_perquery = FT.evaluate_named(
        FT_P,
        FT_qrels_by_split,
        ft_labels,
        write_csv=FT_P.out / "candidate_constrained_5lang.csv",
    )
    display(
        FT_candidate_report.pivot_table(
            index=["split", "language"], columns="system", values="ndcg@10"
        ).round(4)
    )
    best_label, dev_ranking = FT.choose_dev(FT_candidate_report, list(FT_RUNS.values()))
    FT_selected = next(k for k, v in FT_RUNS.items() if v == best_label)
    print("Selected on DL19 only:", FT_selected)
    display(dev_ranking.to_frame("mean_5lang_dev_ndcg@10").round(4))
    sig = FT.significance(FT_candidate_perquery, FT_S2_C100, best_label, split="dl20")
    display(sig.round(4))
    sig.to_csv(
        FT_P.out / "candidate_vs_S2_same_candidates_DL20_bootstrap.csv", index=False
    )
    (FT_P.out / "candidate_experiment_manifest.json").write_text(
        json.dumps(
            {
                "checkpoint_selected_on": "DL19 only",
                "adapter": FT_selected,
                "source": FT.SOURCE,
                "candidate_depth": 100,
                "scope": "S4 top-100 restricted, not full-pool retrieval",
                "old_41k_vector_files": "NEVER used for 500k comparison",
                "metrics": "nDCG@10 linear; binary rel≥2",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
print("Fine-tuning stage result:", FT_selected or "pending")
