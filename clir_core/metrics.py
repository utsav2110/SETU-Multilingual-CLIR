# This file computes retrieval evaluation metrics and aggregates results across splits and languages.
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ProjectPaths, LANGS, SYSTEMS, QUARANTINED
from .artifacts import load_qrels, load_run, load_queries


def per_query(qrels: dict, runs: dict, binary_threshold=2):
    res = {}
    for qid, relevance in qrels.items():
        docs = [doc for doc, _ in runs.get(qid, [])]
        gains = [max(0, relevance.get(d, 0)) for d in docs[:10]]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted((max(0, v) for v in relevance.values()), reverse=True)[:10]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        if idcg == 0:
            continue
        rr = next(
            (
                1 / (i + 1)
                for i, d in enumerate(docs[:10])
                if relevance.get(d, 0) >= binary_threshold
            ),
            0.0,
        )
        total_rel = sum(v >= binary_threshold for v in relevance.values())
        hits = 0
        ap = 0.0
        for i, d in enumerate(docs[:100], 1):
            if relevance.get(d, 0) >= binary_threshold:
                hits += 1
                ap += hits / i
        res[qid] = {
            "ndcg@10": dcg / idcg,
            "mrr@10": rr,
            "map@100": ap / total_rel if total_rel else 0.0,
            "recall@100": hits / total_rel if total_rel else 0.0,
        }
    return res


def evaluate_all(p: ProjectPaths, include_forms=False):
    output = []
    detailed = {}
    forms = ["clean"]
    if include_forms:
        forms = sorted(
            set(
                ["clean"]
                + [
                    x.name.split(".")[1]
                    for x in list(p.queries.glob("*.tsv"))
                    + list((p.data / "variants").glob("*.tsv"))
                    if len(x.name.split(".")) >= 4
                ]
            )
        )
    for split in ("dl19", "dl20"):
        qp = p.queries / f"qrels.{split}.txt"
        if not qp.exists():
            continue
        qrels = load_qrels(qp)
        for lang in LANGS:
            for form in forms:
                qfile = p.queries / f"{lang}.{form}.{split}.tsv"
                if not qfile.exists():
                    qfile = p.data / "variants" / f"{lang}.{form}.{split}.tsv"
                if not qfile.exists():
                    continue
                query_ids = set(load_queries(qfile))
                subset = {qid: judg for qid, judg in qrels.items() if qid in query_ids}
                for rf in sorted(p.runs.glob(f"{lang}.{form}.{split}.*.run")):
                    sys = rf.name.removeprefix(f"{lang}.{form}.{split}.").removesuffix(
                        ".run"
                    )
                    if sys.startswith("S6_"):
                        continue
                    runs = load_run(rf)
                    pq = per_query(subset, runs)
                    macro = {
                        key: (
                            float(np.mean([r[key] for r in pq.values()]))
                            if pq
                            else float("nan")
                        )
                        for key in ("ndcg@10", "mrr@10", "map@100", "recall@100")
                    }
                    row = dict(
                        split=split,
                        language=lang,
                        form=form,
                        system=sys,
                        topics=len(subset),
                        queries_with_results=sum(bool(runs.get(qid)) for qid in subset),
                        status="quarantined" if sys in QUARANTINED else "available",
                        **macro,
                    )
                    output.append(row)
                    detailed[(split, lang, form, sys)] = pq
    df = pd.DataFrame(output)
    if not df.empty:
        df = df.sort_values(
            ["split", "language", "form", "ndcg@10"],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)
    return df, detailed


def select_dev_baseline(df):
    if df.empty:
        return None, pd.DataFrame()
    dev = df[
        (df.split == "dl19")
        & (df.form == "clean")
        & (df.system.isin(SYSTEMS))
        & (~df.system.isin(QUARANTINED))
    ]
    counts = dev.groupby("system")["language"].nunique()
    allowed = counts[counts == len(LANGS)].index
    eligible = dev[dev.system.isin(allowed)]
    scores = (
        eligible.groupby("system", as_index=False)["ndcg@10"]
        .mean()
        .sort_values("ndcg@10", ascending=False)
    )
    return (str(scores.iloc[0].system) if not scores.empty else None), scores


def paired_bootstrap(x, y, resamples=2000, seed=42):
    if not len(x) or len(x) != len(y):
        return None
    dif = np.asarray(x) - np.asarray(y)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(dif), size=(resamples, len(dif)))
    boot = np.mean(dif[sampled], axis=1)
    return {
        "mean_delta": float(np.mean(dif)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "two_sided_bootstrap_p": float(
            min(1, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
        ),
    }


def significance_table(detailed, base, split="dl20"):
    rows = []
    if not base:
        return pd.DataFrame()
    for lang in LANGS:
        key = (split, lang, "clean", base)
        if key not in detailed:
            continue
        base_q = detailed[key]
        for (s, l, form, sys), pq in detailed.items():
            if (
                (s, l, form) != (split, lang, "clean")
                or sys == base
                or sys in QUARANTINED
            ):
                continue
            common = sorted(set(base_q) & set(pq))
            if not common:
                continue
            stats = paired_bootstrap(
                [pq[q]["ndcg@10"] for q in common],
                [base_q[q]["ndcg@10"] for q in common],
            )
            rows.append(
                dict(
                    split=split,
                    language=lang,
                    system=sys,
                    baseline=base,
                    n_topics=len(common),
                    **stats,
                )
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ps = df["two_sided_bootstrap_p"].to_numpy()
    order = np.argsort(ps)
    adjusted = np.zeros(len(ps))
    prev = 0.0
    for i, j in enumerate(order):
        prev = max(prev, min(1.0, float(ps[j]) * (len(ps) - i)))
        adjusted[j] = prev
    df["holm_adjusted_p"] = adjusted
    return df


def export_evaluation(p: ProjectPaths, include_forms=False):
    p.report.mkdir(parents=True, exist_ok=True)
    df, detailed = evaluate_all(p, include_forms=include_forms)
    df.to_csv(p.report / "all_five_languages_metrics.csv", index=False)
    base, summary = select_dev_baseline(df)
    summary.to_csv(p.report / "dev_system_ranking.csv", index=False)
    sig = significance_table(detailed, base)
    sig.to_csv(p.report / "paired_significance_test.csv", index=False)
    (p.report / "research_manifest.json").write_text(
        json.dumps(
            {
                "frozen_reference_read_only": True,
                "newly_selected_dev_baseline": base,
                "excluded_legacy_system": "S6_embeddinggemma",
                "note": "This report does not overwrite original configs/baseline.json; MAP is truncated MAP@100; full-vs-reduced-pool fine-tune runs must not be compared without documenting pooling.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return df, base, sig
