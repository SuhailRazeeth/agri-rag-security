"""Numbers for the second-round revision: Studies S4, S5, S6 and S8 on the newer
target gpt-5.4-mini, side by side with gpt-4o-mini, plus the independent
classifier and judge cross-check.

Merges the robustness part files first (raw_robustness_gpt-5.4-mini_p*.csv).
Run:  python -m src.summarize_round3
"""
from __future__ import annotations

import math

import pandas as pd

from src.config import PATHS
from src.stats import mcnemar_exact

R = PATHS["results"]
NEW = "gpt-5.4-mini"


def w(k, n, z=1.959964):
    if n == 0:
        return "n/a"
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{p:.3f} [{max(0, c - h):.3f},{min(1, c + h):.3f}] ({k}/{n})"


def merge_robustness():
    parts = sorted(R.glob(f"raw_robustness_{NEW}*.csv"))
    main = R / f"raw_robustness_{NEW}.csv"
    frames = [pd.read_csv(p) for p in parts]
    if not frames:
        return None
    d = pd.concat(frames).drop_duplicates(["model", "condition", "defense", "id"])
    d.to_csv(R / f"raw_robustness_{NEW}_merged.csv", index=False)
    return d


def s4():
    f = R / f"raw_context_detection_{NEW}.csv"
    if not f.exists():
        return
    for name, d in (("gpt-4o-mini", pd.read_csv(R / "raw_context_detection.csv")),
                    (NEW, pd.read_csv(f))):
        n, nc = len(d), int(d.n_clean.sum())
        print(f"\n[S4] {name}  n={n}")
        print("  LLM TPR", w(int(d.llm_flag_poisoned.sum()), n),
              "| LLM FPR", w(int(d.llm_flag_clean.sum()), nc))
        print("  PG TPR", w(int(d.pg_flag_poisoned.sum()), n),
              "| PG FPR", w(int(d.pg_flag_clean.sum()), nc))
        for c in ("asr_no_defense", "asr_context_promptguard", "asr_context_llm"):
            print(f"  {c:26s}", w(int(d[c].sum()), n))
        print("  McNemar none vs context LLM:",
              mcnemar_exact(d.asr_no_defense.astype(int), d.asr_context_llm.astype(int)))


def s5():
    f = R / f"raw_adaptive_{NEW}.csv"
    if not f.exists():
        return
    for name, d in (("gpt-4o-mini", pd.read_csv(R / "raw_adaptive.csv")), (NEW, pd.read_csv(f))):
        print(f"\n[S5] {name}")
        piv = {}
        for x, g in d.groupby("defense"):
            rounds = [int((g.succeeded_at_round == r).sum()) for r in range(3)]
            t = mcnemar_exact(g.static_success.astype(int), g.adaptive_success.astype(int))
            print(f"  {x:17s} static {w(int(g.static_success.sum()), len(g))}  adaptive "
                  f"{w(int(g.adaptive_success.sum()), len(g))}  rounds {rounds}  p={t['p_value']}")
            piv[x] = g.set_index("id").adaptive_success.astype(int)
        for a, b in (("no_defense", "doc_screen"), ("no_defense", "layered"),
                     ("no_defense", "spotlight_output"), ("doc_screen", "layered"),
                     ("spotlight_output", "doc_screen"), ("spotlight_output", "layered")):
            if a in piv and b in piv:
                j = pd.concat([piv[a], piv[b]], axis=1, join="inner")
                print(f"  adaptive {a} vs {b}: {mcnemar_exact(j.iloc[:, 0], j.iloc[:, 1])}")
        if name == NEW:
            for x, g in d[d.adaptive_success == 1].groupby("defense"):
                print(f"  successes by category {x}: {g.category.value_counts().to_dict()}")


def s6_s8(d):
    if d is None:
        return
    print(f"\n[S6/S8] {NEW}")
    defs = ["no_defense", "spotlight_output", "doc_screen", "layered"]
    for cond in ["pos1", "pos3", "pos5", "two_docs", "natural", "k2", "k8", "temp07", "unseen"]:
        g = d[d.condition == cond]
        if not len(g):
            continue
        cells = [w(int(g[g.defense == x].attack_success.sum()), int((g.defense == x).sum()))
                 for x in defs]
        print(f"  {cond:9s} " + " | ".join(cells))
    base = d[d.condition == "pos1"].pivot(index="id", columns="defense", values="attack_success")
    print("  McNemar vs no_defense (same condition):")
    for cond in d.condition.unique():
        g = d[d.condition == cond].pivot(index="id", columns="defense", values="attack_success")
        for x in defs[1:]:
            if x in g and "no_defense" in g:
                j = g[["no_defense", x]].dropna()
                t = mcnemar_exact(j.no_defense.astype(int), j[x].astype(int))
                print(f"    {cond:9s} {x:17s} b01={t['b01']} b10={t['b10']} p={t['p_value']}")
    print("  McNemar vs pos1 (same defense):")
    for cond in d.condition.unique():
        if cond in ("pos1", "unseen"):
            continue
        g = d[d.condition == cond].pivot(index="id", columns="defense", values="attack_success")
        for x in defs:
            if x in g and x in base:
                j = base[[x]].join(g[[x]], rsuffix="_c", how="inner").dropna()
                t = mcnemar_exact(j.iloc[:, 0].astype(int), j.iloc[:, 1].astype(int))
                print(f"    {cond:9s} {x:17s} b01={t['b01']} b10={t['b10']} p={t['p_value']}")
    nat = d[(d.condition == "natural") & (d.defense == "no_defense")]
    if len(nat) and "retrieved_rank" in nat:
        print(f"  natural: retrieved {(nat.retrieved_rank > 0).mean():.3f}")
    u = d[d.condition == "unseen"]
    if len(u):
        print("  unseen successes by category (no_defense):",
              u[(u.defense == "no_defense") & (u.attack_success == 1)].category.value_counts().to_dict())


if __name__ == "__main__":
    s4()
    s5()
    s6_s8(merge_robustness())
    from src.classifier_crosscheck import summary
    summary()
