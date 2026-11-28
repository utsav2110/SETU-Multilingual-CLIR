# This file generates result figures and plots for the CLIR experiments.
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, split in zip(axes, ("dl19", "dl20")):
    temp = (
        core_metrics[core_metrics.split == split]
        .pivot(index="language", columns="system", values="ndcg@10")
        .reindex(list(LANGS))
    )
    picks = [
        x
        for x in ("S2_me5_base", "S3_me5_large", "S4_bgem3_dense", "F_valid_rrf5")
        if x in temp
    ]
    temp[picks].plot(
        kind="bar", ax=ax, ylim=(0, 1), title=f"{split.upper()} · nDCG@10", rot=0
    )
    ax.set_xlabel("Query language")
    ax.set_ylabel("nDCG@10 (linear gains)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.show()
coverage = core_metrics.pivot_table(
    index=["split", "system"],
    columns="language",
    values="queries_with_results",
    aggfunc="max",
).reindex(columns=list(LANGS))
display(Markdown("**Judged topic coverage by system**"))
display(coverage.fillna("—"))
print(
    "Paired DL20 bootstrap versus DL19-selected baseline (Holm-adjusted across reported tests):"
)
if significance_df.empty:
    print("Not enough paired runs yet.")
else:
    display(
        significance_df[significance_df.system.isin(CORE_SYSTEMS)]
        .round(4)
        .sort_values(["language", "holm_adjusted_p"])
        .head(25)
    )
