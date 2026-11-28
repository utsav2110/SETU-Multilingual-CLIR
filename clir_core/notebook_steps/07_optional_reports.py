# This file generates optional reports and supplementary experiment summaries.
from pathlib import Path

legacy_metrics_dir = P.root / "artifacts" / "metrics"
optional_reports = [
    "index_ablation.csv",
    "main_ablation.csv",
    "robustness_analysis.csv",
    "error_analysis.csv",
    "latency_stats.csv",
]
for fname in optional_reports:
    f = legacy_metrics_dir / fname
    print("\n" + fname, "AVAILABLE" if f.exists() else "NOT RUN / NOT FOUND")
    if f.exists():
        try:
            temp = pd.read_csv(f)
            print("Rows:", len(temp), "Columns:", list(temp.columns))
            display(temp.head(5))
        except Exception as e:
            print("Could not interpret CSV:", type(e).__name__, str(e)[:180])

variant_dir = P.data / "variants"
expected_groups = {
    (lang, split) for lang in ("hi", "gu", "bn", "kn") for split in ("dl19", "dl20")
}
for kind in ("roman_synth", "roman_noisy_synth"):
    paths = sorted(variant_dir.glob(f"*.{kind}.*.tsv"))
    present_groups = {
        (lang, split)
        for lang, split in expected_groups
        if (variant_dir / f"{lang}.{kind}.{split}.tsv").is_file()
    }
    print(
        f"{kind}: {len(paths)} files; {len(present_groups)}/{len(expected_groups)} expected language/split groups"
    )
    if expected_groups - present_groups:
        print("Missing groups:", sorted(expected_groups - present_groups))
for kind in ("codemix", "asr"):
    print(
        f'{kind}: {len(list(variant_dir.glob(f"*.{kind}.*.tsv")))} matching files (not evaluated by this audit)'
    )
