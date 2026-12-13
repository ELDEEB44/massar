from __future__ import annotations

import argparse
import random
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .question_bank import BANK, BY_ID

WORD = re.compile(r"[a-z][a-z'\-]+")
BANDS = (50, 75)


def questions_sheet(per_role: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for role in sorted({q.role for q in BANK if q.role}):
        pool = [q for q in BANK if q.role == role and q.kind == "technical"]
        rng.shuffle(pool)
        picked, seen = [], set()
        for q in pool:
            if q.difficulty not in seen:
                picked.append(q), seen.add(q.difficulty)
        picked += [q for q in pool if q not in picked][: max(0, per_role - len(picked))]
        rows += [{"question_id": q.id, "role": role, "difficulty": q.difficulty, "question": q.text, "answer": "", "author": ""} for q in picked[:per_role]]
    return pd.DataFrame(rows)


def rating_sheet(answers: pd.DataFrame, n_raters: int = 3, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = answers.dropna(subset=["answer"])
    df = df[df["answer"].astype(str).str.strip().str.len() > 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["item_id"] = [f"item{i + 1:03d}" for i in range(len(df))]
    sheet = pd.DataFrame({"item_id": df["item_id"], "question": df["question"],
                          "reference": [BY_ID[q].reference if q in BY_ID else "" for q in df["question_id"]], "answer": df["answer"]})
    for r in range(1, n_raters + 1):
        sheet[f"rater_{r}"] = ""
    key = df[["item_id", "question_id"] + (["author"] if "author" in df else [])]
    return sheet, key


def _rank(x):
    return pd.Series(x).rank(method="average").to_numpy()


def spearman(a, b) -> float:
    a, b = _rank(a), _rank(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def _band(x):
    return np.digitize(np.asarray(x, float), BANDS)


def quadratic_kappa(a, b, k: int = 3) -> float:
    a, b = _band(a), _band(b)
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else float("nan")


def boot(fn, n: int, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    vals = [v for v in (fn(rng.integers(0, n, n)) for _ in range(reps)) if not np.isnan(v)]
    return fn(np.arange(n)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def overlap_baseline(answer: str, reference: str) -> float:
    ref = set(WORD.findall(reference.lower())) - {"the", "and", "that", "this", "with", "for", "are", "you", "can"}
    got = set(WORD.findall(answer.lower()))
    return len(ref & got) / max(1, len(ref))


def system_scores(df: pd.DataFrame, toolkit, question_ids) -> pd.DataFrame:
    from .engine.evaluator import evaluate
    rows = []
    for qid, ans in zip(question_ids, df["answer"]):
        ev = evaluate(BY_ID[qid], str(ans), toolkit)
        rows.append({"rubric": ev["overall"], "moe": (ev.get("moe") or {}).get("overall", np.nan),
                     "similarity_only": 100 * ev["signals"]["similarity_to_reference"], "concepts_only": 100 * ev["signals"]["concept_coverage"],
                     "words": ev["signals"]["words"]})
    return pd.DataFrame(rows)


def analyse(labelled: pd.DataFrame, key: pd.DataFrame, toolkit) -> dict:
    df = labelled.merge(key, on="item_id")
    rater_cols = [c for c in df.columns if c.startswith("rater_")]
    R_all = df[rater_cols].apply(pd.to_numeric, errors="coerce")
    keep = R_all.notna().any(axis=1)
    df, R = df[keep].reset_index(drop=True), R_all[keep].reset_index(drop=True)
    human = R.mean(axis=1).to_numpy()
    n = len(df)
    if n < 20:
        raise ValueError(f"only {n} labelled answers; need at least 20 for the confidence intervals to mean anything (aim for 60-90)")
    sysdf = system_scores(df, toolkit, df["question_id"])
    preds = {
        "MASAAR rubric (official score)": sysdf["rubric"].to_numpy(),
        "MASAAR expert panel (MoE)": sysdf["moe"].to_numpy(),
        "embedding similarity only": sysdf["similarity_only"].to_numpy(),
        "concept coverage only": sysdf["concepts_only"].to_numpy(),
        "baseline: answer length": sysdf["words"].to_numpy(float),
        "baseline: keyword overlap with reference": np.array([overlap_baseline(a, r) for a, r in zip(df["answer"], df["reference"])]) * 100,
    }
    out = {"n": n, "n_raters": int(R.notna().any(axis=0).sum()), "human_mean": float(np.mean(human)), "human_sd": float(np.std(human)), "rows": {}}
    for name, p in preds.items():
        ok = ~np.isnan(p)
        h, q = human[ok], p[ok]
        row = {"spearman": boot(lambda idx: spearman(h[idx], q[idx]), len(h))}
        if not name.startswith("baseline: answer length") and not name.startswith("baseline: keyword"):
            row["mae"] = boot(lambda idx: float(np.mean(np.abs(h[idx] - q[idx]))), len(h))
            row["within_15"] = float(np.mean(np.abs(h - q) <= 15))
            row["band_accuracy"] = float(np.mean(_band(h) == _band(q)))
            row["kappa"] = quadratic_kappa(h, q)
        out["rows"][name] = row
    out["rows"]["baseline: always predict the human mean"] = {
        "mae": boot(lambda idx: float(np.mean(np.abs(human[idx] - np.mean(human)))), n), "within_15": float(np.mean(np.abs(human - np.mean(human)) <= 15)),
        "band_accuracy": float(np.mean(_band(human) == _band([np.mean(human)] * n)))}
    pairs = [(a, b) for a, b in combinations(rater_cols, 2) if R[[a, b]].dropna().shape[0] >= 10]
    out["inter_rater"] = ({"spearman": float(np.nanmean([spearman(*R[[a, b]].dropna().T.to_numpy()) for a, b in pairs])),
                           "kappa": float(np.nanmean([quadratic_kappa(*R[[a, b]].dropna().T.to_numpy()) for a, b in pairs])),
                           "mae": float(np.mean([np.mean(np.abs(R[a] - R[b]).dropna()) for a, b in pairs])), "pairs": len(pairs)} if pairs else None)
    out["by_difficulty"] = {d: {"n": int((df["question_id"].map(lambda q: BY_ID[q].difficulty) == d).sum())}
                            for d in ("Easy", "Medium", "Hard")}
    return out


def render(res: dict) -> str:
    f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    L = ["# Grader vs human raters (auto-generated)\n",
         f"{res['n']} answers, {res['n_raters']} raters, human mean {res['human_mean']:.1f} (sd {res['human_sd']:.1f}). Brackets: 95 % bootstrap intervals over answers.\n",
         "| Grader | Spearman rho | MAE (points) | within 15 points | weak/mid/strong accuracy | quadratic kappa |", "|---|---|---|---|---|---|"]
    for name, r in res["rows"].items():
        rho = f(r["spearman"]) if "spearman" in r else "-"
        mae = f(r["mae"]) if "mae" in r else "-"
        if "within_15" in r:
            L.append(f"| {name} | {rho} | {mae} | {r['within_15']:.0%} | {r['band_accuracy']:.0%} | {r['kappa']:.2f} |" if "kappa" in r
                     else f"| {name} | {rho} | {mae} | {r['within_15']:.0%} | {r['band_accuracy']:.0%} | - |")
        else:
            L.append(f"| {name} | {rho} | - | - | - | - |")
    ir = res["inter_rater"]
    if ir:
        L += ["", f"Humans against each other ({ir['pairs']} rater pairs): Spearman {ir['spearman']:.2f}, quadratic kappa {ir['kappa']:.2f}, mean absolute difference {ir['mae']:.1f} points. "
              "No grader should be expected to agree with the human mean much better than people agree with each other."]
    L += ["", "Reading guide: the rubric is worth keeping if its Spearman rho clearly beats both length and keyword-overlap baselines, and its MAE beats always-predict-the-mean. "
          "Report whichever way it comes out; a weak result with a clear diagnosis is a valid Lab 8 finding.\n"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare MASAAR's grader with human ratings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("questions")
    q.add_argument("--per-role", type=int, default=4)
    q.add_argument("--out", default="questions.csv")
    r = sub.add_parser("rating")
    r.add_argument("--answers", required=True)
    r.add_argument("--out", default="rating.csv")
    r.add_argument("--key", default="key.csv")
    r.add_argument("--raters", type=int, default=3)
    s = sub.add_parser("score")
    s.add_argument("--labelled", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--report", default="docs/GRADER_RESULTS.md")
    a = ap.parse_args()
    if a.cmd == "questions":
        questions_sheet(a.per_role).to_csv(a.out, index=False)
        print(f"wrote {a.out}: fill the 'answer' and 'author' columns")
    elif a.cmd == "rating":
        sheet, key = rating_sheet(pd.read_csv(a.answers), a.raters)
        sheet.to_csv(a.out, index=False)
        key.to_csv(a.key, index=False)
        print(f"wrote {a.out} for the raters and {a.key} (keep it apart)")
    else:
        from .engine.toolkit import load_toolkit
        res = analyse(pd.read_csv(a.labelled), pd.read_csv(a.key), load_toolkit())
        Path(a.report).write_text(render(res))
        print(render(res))


if __name__ == "__main__":
    main()
