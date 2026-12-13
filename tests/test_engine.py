import json

import pytest

from masaar.engine import interview
from masaar.engine.adaptive import choose_next, decide
from masaar.engine.evaluator import WEIGHTS, evaluate, overall_score, rubric_from_features
from masaar.engine.prompts import GeneratedQuestion, build_question_prompt, parse_json
from masaar.engine.providers import BankProvider, LLMProvider, ProviderError
from masaar.engine.report import build_report
from masaar.nn.moe import FEATURES
from masaar.question_bank import BANK, BY_ID, ROLES, candidates
from masaar.store import Store

STRONG = ("An INNER JOIN returns only the rows that have a match in both tables on the join condition. A LEFT JOIN keeps all rows "
          "from the left table, and when there is no matching row the right-side columns are NULL. For example, joining customers to "
          "orders with a LEFT JOIN shows customers with no orders, which is useful because you can find inactive customers. "
          "I would check the row counts to verify the join did not duplicate rows.")
CFG = dict(candidate="Test", role="Data Analyst", level="Junior", kind="Technical", difficulty_mode="Adaptive", total=4, seed=1)


def test_bank_covers_every_role_and_difficulty():
    for role in ROLES:
        diffs = {q.difficulty for q in candidates(role, "Technical")}
        assert diffs == {"Easy", "Medium", "Hard"}
    assert all(len(q.concepts) >= 3 and q.reference for q in BANK)


@pytest.mark.parametrize("answer,low,high", [
    (STRONG, 80, 100),
    ("Inner join gives the rows that match in both tables. Left join gives more rows.", 35, 70),
    ("Overfitting is when a model memorizes noise in the training data and does not generalize.", 0, 30),
    ("asdkj qwoeiu zxcmnb poiuy lkjhg mnbvc qwerty asdfg", 0, 5),
    ("inner join left join null no match join key on clause", 0, 40),
    ("I don't know, not sure about joins.", 0, 15),
    ("Explain the difference between INNER JOIN and LEFT JOIN, and when a LEFT JOIN produces NULLs.", 0, 25),
    ("", 0, 0),
])
def test_scores_are_grounded_in_the_answer(toolkit, answer, low, high):
    ev = evaluate(BY_ID["da-m1"], answer, toolkit)
    assert low <= ev["overall"] <= high, ev["overall"]
    for c in WEIGHTS:
        assert 0 <= ev[c] <= 100


def test_evaluation_is_explainable(toolkit):
    ev = evaluate(BY_ID["da-m1"], STRONG, toolkit)
    assert set(ev["covered_concepts"]) >= {"inner join", "left join", "nulls"}
    assert all(e in STRONG for e in ev["evidence"])
    assert set(ev["explain"]) == set(WEIGHTS)
    assert ev["overall"] == overall_score({c: ev[c] for c in WEIGHTS})
    assert ev["moe"]["selected"] and len(ev["moe"]["selected"]) == 2
    assert ev["moe"]["agreement_mae"] < 15
    assert any("left join" in x.lower() for x in ev["matched_terms"])


def test_negated_sentences_do_not_count(toolkit):
    ev = evaluate(BY_ID["da-m1"], "I don't know what a left join or null is. I have never used SQL at work before today.", toolkit)
    assert "left join" not in ev["covered_concepts"]


def test_rubric_is_a_pure_function_of_signals():
    f = {k: 1.0 for k in FEATURES}
    assert all(v == 100 for v in rubric_from_features(f).values())
    f["validity"] = 0.0
    assert all(v == 0 for v in rubric_from_features(f).values())


@pytest.mark.parametrize("score,missing,words,expected", [
    (85, [], 60, "harder"), (60, ["nulls"], 60, "followup"), (60, [], 60, "same"), (30, ["x"], 60, "easier"), (5, ["x"], 2, "clarify"),
])
def test_adaptive_rules(score, missing, words, expected):
    ev = {"overall": score, "missing_concepts": missing, "signals": {"words": words, "validity": 1.0}}
    d = decide(ev, "Medium", adaptive=True, is_followup=False)
    assert d.action == expected
    assert d.difficulty == {"harder": "Hard", "easier": "Easy"}.get(expected, "Medium")


def test_fixed_difficulty_does_not_change():
    assert decide({"overall": 95, "missing_concepts": [], "signals": {"words": 50, "validity": 1}}, "Easy", False, False).difficulty == "Easy"


def test_selection_prefers_target_difficulty_and_never_repeats():
    cands = candidates("Data Analyst", "Technical")
    q, table = choose_next(cands, {"da-e1"}, "Hard", set(), None, None, {"temperature": 0.0, "top_k": 0, "top_p": 1.0}, 0)
    assert q.difficulty == "Hard" and q.id != "da-e1"
    assert abs(sum(r["prob"] for r in table) - 1) < 1e-4
    assert sum(r["votes"] for r in table) == 5


def test_self_consistency_majority_vote():
    from masaar.engine.adaptive import self_consistent
    assert self_consistent([2, 1, 2, 0, 2]) == 2
    assert self_consistent([1, 0]) == 1


def test_feedback_and_decisions_are_bilingual(toolkit):
    ev = evaluate(BY_ID["da-m1"], "Inner join gives the rows that match in both tables. Left join gives more rows.", toolkit)
    assert ev["strengths_ar"] and ev["weaknesses_ar"] and ev["improvement_ar"]
    d = decide(ev, "Medium", True, False)
    assert d.reason and d.reason_ar


def test_interview_flow_adapts_and_reports(toolkit, tmp_path):
    provider = BankProvider()
    state = interview.start(dict(CFG), provider, toolkit)
    assert state["difficulty"] == "Easy"
    first = BY_ID[state["question"]["id"]]
    interview.submit(state, first.reference + " For example I used this because it matters, and I would test it.", "typing", provider, toolkit)
    assert state["history"][0]["decision"]["action"] in ("harder", "followup", "same")
    while state["status"] == "active":
        interview.submit(state, "ok", "typing", provider, toolkit)
    assert len(state["history"]) == 4
    assert len({h["question_id"] for h in state["history"] if "~" not in h["question_id"]}) == len([h for h in state["history"] if "~" not in h["question_id"]])
    report = build_report(state)
    assert report["question_count"] == 4 and 0 <= report["overall_score"] <= 100
    assert report["recommendations"] and report["decisions"][-1]["action"] == "finish"
    assert report["verdict"]["key"] in {"ready", "almost", "practise", "basics"} and report["verdict"]["ar"]
    store = Store(f"sqlite:///{tmp_path / 't.db'}")
    sid = store.create_session(state["config"], provider.label)
    for item in state["history"]:
        store.save_answer(sid, item)
    store.complete(sid, report)
    assert store.sessions()[0]["status"] == "completed"
    assert store.report(sid)["overall_score"] == report["overall_score"]
    assert len(store.answered()) == 4


def test_prompt_context_budget(toolkit):
    hist = [{"question": "Q" * 50, "answer": "word " * 120, "evaluation": {"overall": 50}} for _ in range(6)]
    tight = build_question_prompt(CFG, hist, "Medium", True, toolkit.tokenizer, context_budget=1200)
    loose = build_question_prompt(CFG, hist, "Medium", False, toolkit.tokenizer, context_budget=5000)
    assert tight["stats"]["turns_dropped"] > 0 and tight["stats"]["tokens"] <= 1200 and tight["stats"]["turns_included"] > 0
    assert loose["stats"]["turns_dropped"] == 0 and "Examples" not in loose["messages"][0]["content"]


def test_parse_json_validates_schema():
    good = 'Sure: {"question": "What is a KV cache?", "topic": "llm", "difficulty": "Medium", "concepts": ["keys", "values"], "reference": "It caches keys and values."}'
    assert parse_json(good, GeneratedQuestion).topic == "llm"
    for bad in ["no json here", '{"question": "x"}', good.replace('"llm"', '"astrology"')]:
        with pytest.raises(Exception):
            parse_json(bad, GeneratedQuestion)


class _FakeClient:
    model = "fake"

    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def complete(self, *a, **k):
        if self.error:
            raise self.error
        return self.reply


def test_llm_provider_uses_valid_reply_and_falls_back_on_errors(toolkit):
    reply = json.dumps({"question": "How would you detect duplicate rows in a table?", "topic": "sql", "difficulty": "Easy",
                        "concepts": ["group by", "count", "having"], "reference": "Group by the key columns and keep groups with count greater than one."})
    state = interview.start(dict(CFG), LLMProvider(_FakeClient(reply)), toolkit)
    assert state["question"]["source"] == "llm"
    for client in (_FakeClient(error=ProviderError("rate limited")), _FakeClient("not json")):
        state = interview.start(dict(CFG), LLMProvider(client), toolkit)
        assert state["question"]["source"] == "bank" and state["question_meta"]["fallback_reason"]


def test_grader_eval_harness_measures_agreement(toolkit):
    import numpy as np
    import pandas as pd

    from masaar import grader_eval as G

    qs = G.questions_sheet(per_role=3)
    assert len(qs) == 24 and set(qs["difficulty"]) == {"Easy", "Medium", "Hard"} and (qs["answer"] == "").all()
    rng = np.random.default_rng(0)
    rows = []
    for _, r in qs.iterrows():
        ref = BY_ID[r.question_id].reference
        words = ref.split()
        for quality, answer in (("strong", ref), ("partial", " ".join(words[: max(6, len(words) // 3)])), ("weak", "I think it is related but I am not sure.")):
            rows.append({"question_id": r.question_id, "question": r.question, "answer": answer, "author": f"p{len(rows) % 6}"})
    sheet, key = G.rating_sheet(pd.DataFrame(rows), n_raters=3)
    assert {"rater_1", "rater_2", "rater_3"} <= set(sheet.columns) and "author" not in sheet.columns and sheet["item_id"].is_unique
    sys_scores = G.system_scores(sheet.merge(key, on="item_id"), toolkit, key.set_index("item_id").loc[sheet["item_id"], "question_id"])
    for noise, name in ((4.0, "agree"), (None, "random")):
        lab = sheet.copy()
        for i in (1, 2, 3):
            lab[f"rater_{i}"] = (np.clip(sys_scores["rubric"].to_numpy() + rng.normal(0, noise, len(lab)), 0, 100) if noise else rng.uniform(0, 100, len(lab)))
        res = G.analyse(lab, key, toolkit)
        rho = res["rows"]["MASAAR rubric (official score)"]["spearman"]
        if name == "agree":
            assert rho[0] > 0.9 and rho[1] > 0.85 and res["inter_rater"]["spearman"] > 0.9
            assert res["rows"]["MASAAR rubric (official score)"]["mae"][0] < 8
            assert "Grader vs human raters" in G.render(res)
        else:
            assert rho[1] < 0.2 < 0.9 and abs(res["inter_rater"]["spearman"]) < 0.3
    assert abs(G.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9 and G.quadratic_kappa([10, 60, 90] * 5, [10, 60, 90] * 5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        G.analyse(lab.head(10), key, toolkit)
