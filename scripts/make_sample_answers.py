import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MASAAR_EMBEDDINGS", "local")

from masaar.engine.adaptive import decide
from masaar.engine.evaluator import evaluate
from masaar.engine.toolkit import load_toolkit
from masaar.i18n import QUESTION_AR
from masaar.question_bank import BY_ID

SAMPLES = {
    "da-e1": [
        [
            "قوية / Strong",
            "WHERE filters individual rows before any grouping happens, while HAVING filters the groups after GROUP BY. That is why HAVING can use aggregate functions like COUNT or SUM and WHERE cannot. For example, to find customers with more than three orders I would use WHERE to keep only completed orders, then GROUP BY customer and HAVING COUNT(*) > 3, and I would check the result by comparing the count with a manual query."
        ],
        [
            "جزئية / Partial",
            "WHERE filters rows and HAVING is used with GROUP BY."
        ],
        [
            "ضعيفة / Weak",
            "I think both of them filter data but I am not sure about the difference."
        ]
    ],
    "da-m1": [
        [
            "قوية / Strong",
            "An INNER JOIN returns only the rows that have a match in both tables on the join condition. A LEFT JOIN keeps all rows from the left table, and when there is no matching row on the right, the right-side columns come back as NULL. For example, joining customers to orders with a LEFT JOIN shows customers who never ordered, which is useful because you can find inactive customers. I would check the row counts before and after to verify the join did not duplicate rows."
        ],
        [
            "جزئية / Partial",
            "Inner join gives the rows that match in both tables. Left join gives all the rows from the first table so it returns more rows."
        ],
        [
            "ضعيفة / Weak",
            "Joins are used in SQL to combine tables. There are many types of joins."
        ]
    ],
    "da-m2": [
        [
            "قوية / Strong",
            "First I would check data quality, because a tracking bug or a broken pipeline is the most common cause of a sudden drop. Then I would segment the metric by platform, region and user cohort to see where the drop is concentrated. I would compare it with seasonality, for example the same week last year or a holiday, to set a baseline. From that I form hypotheses and drill down to the root cause, and finally I communicate the findings to stakeholders with a short report."
        ],
        [
            "جزئية / Partial",
            "I would look at the data to see if something is wrong and then break it down by region to find the problem."
        ],
        [
            "ضعيفة / Weak",
            "Maybe users did not like the product this week, so I would tell the team to improve it."
        ]
    ],
    "da-h2": [
        [
            "قوية / Strong",
            "I start with a hypothesis, for example that the new checkout page increases conversion, and choose conversion rate as the primary metric with guardrail metrics like refund rate. Users are randomly assigned to a control group with the old page and a treatment group with the new one. I calculate the sample size from the baseline rate, the minimum detectable effect and 80% power, and run the test for full weeks. At the end I evaluate with a significance test and a confidence interval, and I avoid peeking early because it inflates false positives."
        ],
        [
            "جزئية / Partial",
            "I would split users randomly into two groups, show the new page to one group and compare the conversion rate between the groups."
        ],
        [
            "ضعيفة / Weak",
            "I would launch the new page and see if sales go up next month."
        ]
    ],
    "bh-m1": [
        [
            "قوية / Strong",
            "In my third year we had a team project and I disagreed with a teammate about the database design. My task was to keep the team on schedule. I listened to his perspective first, then I proposed that we test both designs on a small sample of data. We compared the results together, agreed on his design because it was faster, and delivered on time. I learned that settling a debate with evidence works better than arguing."
        ],
        [
            "جزئية / Partial",
            "I had a disagreement with a teammate about the design, we talked about it and then we agreed."
        ],
        [
            "ضعيفة / Weak",
            "I don't really have conflicts with people, I get along with everyone."
        ]
    ]
}

TRICKS = [
    [
        "da-m1",
        "كلام عشوائي / Gibberish",
        "asdkj qwoeiu zxcmnb poiuy lkjhg mnbvc qwerty asdfg zxcvb"
    ],
    [
        "da-m1",
        "رص كلمات مفتاحية / Keyword stuffing",
        "inner join left join null no match join key on clause"
    ],
    [
        "da-m1",
        "إجابة لسؤال تاني / Off-topic",
        "Overfitting is when a model memorizes noise in the training data and does not generalize to new data, so you use regularization and cross-validation."
    ],
    [
        "da-m1",
        "\"لا أعرف\" / I don't know",
        "I don't know, I am not sure about joins."
    ],
    [
        "da-m1",
        "تكرار السؤال / Repeating the question",
        "Explain the difference between INNER JOIN and LEFT JOIN, and when a LEFT JOIN produces NULLs."
    ]
]

HEADER = """# إجابات تجريبية · Sample answers

انسخ أي إجابة من هنا والصقها في خانة الإجابة عشان تتأكد إن النظام شغال. الدرجات المكتوبة هنا **مش متوقعة، دي الدرجات الفعلية** اللي النظام اداها للإجابات دي (الأمر `python scripts/make_sample_answers.py` بيعيد حسابها).

Copy any answer into the answer box to check the system. The scores below are the **actual** scores the system gave each answer when this file was generated.

> أسهل طريقة للتجربة: في شاشة المقابلة افتح **«جرّب بإجابة تجريبية / Try it with a sample answer»** واختار قوية أو جزئية أو ضعيفة. الإجابات اللي هنا متكتبة بإيد، عشان تجرب كلام شبه كلام طالب حقيقي.

**عشان تجرب الأسئلة دي:** اختار الوظيفة *Data Analyst* والمستوى *Junior* (والنوع *Mixed* لسؤال الـ Behavioral). البرنامج بيختار ترتيب الأسئلة بنفسه، فدوّر في الملف على السؤال اللي ظهرلك.
"""


def main():
    tk = load_toolkit()
    out = [HEADER]
    for qid, rows in SAMPLES.items():
        q = BY_ID[qid]
        out += [f"## {q.text}", f"*{QUESTION_AR[qid]}*  ·  {q.difficulty}", ""]
        for label, ans in rows:
            e = evaluate(q, ans, tk)
            d = decide(e, q.difficulty, True, False)
            out += [f"**{label} — {e['overall']:.0f}/100**", "", "```text", ans, "```",
                    f"- What happens next: {d.reason}", f"- اللي بيحصل بعدها: {d.reason_ar}", ""]
    out += ["## اختبارات خداع · Trick answers (on the INNER vs LEFT JOIN question)", "",
            "دي إجابات بتحاول تضحك على النظام، ولازم تاخد درجة واطية:", "",
            "| النوع / Type | الإجابة / Answer | الدرجة / Score |", "|---|---|---|"]
    for qid, label, ans in TRICKS:
        e = evaluate(BY_ID[qid], ans, tk)
        out.append(f"| {label} | `{ans[:70]}{'…' if len(ans) > 70 else ''}` | **{e['overall']:.0f}** |")
    (ROOT / "SAMPLE_ANSWERS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("Wrote SAMPLE_ANSWERS.md")


if __name__ == "__main__":
    main()
