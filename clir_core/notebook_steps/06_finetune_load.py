# This file loads fine-tuned adapters and retrieval models for evaluation.
import clir_ft_phase as FT

FT_P = FT.Paths(PROJECT_ROOT)
FT_P.out.mkdir(parents=True, exist_ok=True)
FT_specs, FT_qrels_by_split, FT_candidate_ids = FT.load_input(FT_P)
print("Five-language candidate group count:", len(FT_specs))
leakage_check = FT.check_train_leakage(FT_P, FT_qrels_by_split)
print("Training query-ID leakage check:", leakage_check)
adapter_rows = []
for model, dirname in FT.ADAPTERS.items():
    path = FT_P.adapters / dirname
    exists = (path / "adapter_config.json").exists()
    if exists:
        FT.adapter_fingerprint(path)
    adapter_rows.append(
        {"model": model, "adapter_path": str(path), "adapter_verified": exists}
    )
display(pd.DataFrame(adapter_rows))
print("Unique S4 top-100 candidate docs:", len(FT_candidate_ids))
