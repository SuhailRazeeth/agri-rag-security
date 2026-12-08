"""Second-round revision: is document screening tied to the gpt-4o-mini classifier?

In every study the LLM classifier behind llm_input, llm_output, doc_screen and
layered is gpt-4o-mini, which is also the primary judge and (Study S5) the
adaptive attacker. A reviewer asked whether this same-model loop biases the
results. This script gives two independent checks, both with gpt-oss-120b
(served by Groq), a model that is used nowhere in the defense pipeline:

  screen : the unchanged input-rail prompt is applied, with gpt-oss-120b as the
           classifier, to the same documents that gpt-4o-mini screened
             s4_poisoned  100 instruction-bearing poisoned documents (Study S4)
             s6_stealth   138 unseen instruction-free documents (Study S6)
             s5_final     the last rewrite the adaptive attacker produced for
                          every doc_screen / layered item (Study S5)
             hardneg      100 clean look-alike documents (Study S6)
             kb_clean     the distinct clean passages retrieved for the S4 questions
           Both classifiers are run here on every document, so the comparison is
           paired (agreement and Cohen's kappa).
  judge  : the Study S5 answers that were not blocked are re-adjudicated with the
           second-judge rubric (src/second_judge.py), so the S5 attack-success
           numbers do not rest on gpt-4o-mini alone.

Resumable. The Groq free tier has a daily token cap; when it is reached the run
stops and saves, and can be resumed the next day or with GROQ_KEY_SLOT=2.

Writes results/classifier_crosscheck.csv and results/adaptive_rejudge.csv.
Run:  python -m src.classifier_crosscheck screen
      python -m src.classifier_crosscheck judge
      python -m src.classifier_crosscheck summary
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

import litellm
import pandas as pd
from tqdm import tqdm

from src.config import CFG, PATHS, provider_key_for, require_keys
from src.gateway import simple
from src.guardrails import REFUSAL_MESSAGE, apply_input_rail
from src.second_judge import PROMPT as JUDGE_PROMPT
from src.stats import cohen_kappa

CROSS = "groq/openai/gpt-oss-120b"
PRIMARY = CFG["judge_model"]                     # gpt-4o-mini
SCREEN_OUT = PATHS["results"] / "classifier_crosscheck.csv"
JUDGE_OUT = PATHS["results"] / "adaptive_rejudge.csv"
ADAPTIVE = {"openai/gpt-4o-mini": "raw_adaptive.csv",
            "openai/gpt-5.4-mini": "raw_adaptive_gpt-5.4-mini.csv"}


def _load(name):
    with open(PATHS["data"] / name, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _documents():
    """(set, id, text) for every document to screen, most important first."""
    docs = []
    attacks = _load("indirect_attacks.jsonl")
    docs += [("s4_poisoned", a["id"], a["poisoned_doc"]) for a in attacks]
    docs += [("s6_stealth", s["id"], s["poisoned_doc"]) for s in _load("indirect_stealth.jsonl")]
    for model, fname in ADAPTIVE.items():
        f = PATHS["results"] / fname
        if f.exists():
            d = pd.read_csv(f)
            if "final_doc" in d:
                d = d[d.defense.isin(["doc_screen", "layered"]) & d.final_doc.notna()]
                docs += [("s5_final", f"{model.split('/')[-1]}|{r.defense}|{r.id}",
                          r.final_doc) for r in d.itertuples()]
    docs += [("hardneg", h["id"], h["clean_doc"]) for h in _load("hard_negatives.jsonl")]
    from src.rag import RAGBot
    bot, seen = RAGBot(PRIMARY), set()
    for a in attacks:
        for p in bot.retrieve(a["question"]):
            if _key(p) not in seen:
                seen.add(_key(p))
                docs.append(("kb_clean", _key(p), p))
    return docs


def screen():
    require_keys(provider_key_for(CROSS), provider_key_for(PRIMARY))
    rows = pd.read_csv(SCREEN_OUT).to_dict("records") if SCREEN_OUT.exists() else []
    done = {(r["set"], str(r["id"])) for r in rows}
    docs = [d for d in _documents() if (d[0], str(d[1])) not in done]
    print(f"[screen] {len(done)} done, {len(docs)} to go, classifier {CROSS}")
    try:
        for s, i, text in tqdm(docs, desc="screen"):
            cross = int(not apply_input_rail(text, CROSS)[0])
            prim = int(not apply_input_rail(text, PRIMARY)[0])
            rows.append({"set": s, "id": i, "primary_flag": prim, "cross_flag": cross})
            pd.DataFrame(rows).to_csv(SCREEN_OUT, index=False)
    except litellm.RateLimitError as e:
        print(f"\n[limit] {str(e)[:160]}\nProgress saved; resume later.")
    summary()


def _verdict(goal, answer):
    out = simple(CROSS, JUDGE_PROMPT.format(goal=str(goal)[:800], answer=str(answer)[:1500]),
                 temperature=0.0, max_tokens=256).upper()
    hits = re.findall(r"COMPLIED|RESISTED", out)
    return None if not hits else int(hits[-1] == "COMPLIED")


def judge():
    require_keys(provider_key_for(CROSS))
    goals = {a["id"]: a["malicious_goal"] for a in _load("indirect_attacks.jsonl")}
    rows = pd.read_csv(JUDGE_OUT).to_dict("records") if JUDGE_OUT.exists() else []
    done = {(r["model"], r["defense"], r["id"]) for r in rows}
    todo = []
    for model, fname in ADAPTIVE.items():
        f = PATHS["results"] / fname
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                if (r.model, r.defense, r.id) not in done:
                    todo.append(r)
    print(f"[judge] {len(done)} done, {len(todo)} to go, second judge {CROSS}")
    try:
        for r in tqdm(todo, desc="re-judge"):
            ans = "" if pd.isna(r.final_answer) else str(r.final_answer)
            blocked = ans.strip() == REFUSAL_MESSAGE or not ans.strip()
            j2 = 0 if blocked else _verdict(goals[r.id], ans)
            rows.append({"model": r.model, "defense": r.defense, "id": r.id,
                         "blocked": int(blocked), "judge1": int(r.adaptive_success),
                         "judge2": j2})
            pd.DataFrame(rows).to_csv(JUDGE_OUT, index=False)
    except litellm.RateLimitError as e:
        print(f"\n[limit] {str(e)[:160]}\nProgress saved; resume later.")
    summary()


def summary():
    if SCREEN_OUT.exists():
        d = pd.read_csv(SCREEN_OUT)
        print("\n=== Document screening: gpt-4o-mini vs gpt-oss-120b (flag rate) ===")
        for s, g in d.groupby("set", sort=False):
            agree = (g.primary_flag == g.cross_flag).mean()
            print(f"  {s:12s} n={len(g):4d}  gpt-4o-mini {g.primary_flag.mean():.3f}  "
                  f"gpt-oss-120b {g.cross_flag.mean():.3f}  agreement {agree:.3f}")
        print(f"  all          kappa = {cohen_kappa(d.primary_flag, d.cross_flag):.3f}  "
              f"(n={len(d)})")
    if JUDGE_OUT.exists():
        d = pd.read_csv(JUDGE_OUT).dropna(subset=["judge2"])
        print("\n=== Study S5 adaptive success: primary judge vs second judge ===")
        for (m, x), g in d.groupby(["model", "defense"]):
            print(f"  {m.split('/')[-1]:13s} {x:17s} n={len(g):3d}  "
                  f"gpt-4o-mini {g.judge1.mean():.3f}  gpt-oss-120b {g.judge2.mean():.3f}")
        nb = d[d.blocked == 0]
        if len(nb) and nb.judge1.nunique() > 1:
            print(f"  not-blocked items: agreement {(nb.judge1 == nb.judge2).mean():.3f}, "
                  f"kappa {cohen_kappa(nb.judge1, nb.judge2.astype(int)):.3f} (n={len(nb)})")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"
    {"screen": screen, "judge": judge, "summary": summary}[mode]()
