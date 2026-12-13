# إجابات تجريبية · Sample answers

انسخ أي إجابة من هنا والصقها في خانة الإجابة عشان تتأكد إن النظام شغال. الدرجات المكتوبة هنا **مش متوقعة، دي الدرجات الفعلية** اللي النظام اداها للإجابات دي (الأمر `python scripts/make_sample_answers.py` بيعيد حسابها).

Copy any answer into the answer box to check the system. The scores below are the **actual** scores the system gave each answer when this file was generated.

> أسهل طريقة للتجربة: في شاشة المقابلة افتح **«جرّب بإجابة تجريبية / Try it with a sample answer»** واختار قوية أو جزئية أو ضعيفة. الإجابات اللي هنا متكتبة بإيد، عشان تجرب كلام شبه كلام طالب حقيقي.

**عشان تجرب الأسئلة دي:** اختار الوظيفة *Data Analyst* والمستوى *Junior* (والنوع *Mixed* لسؤال الـ Behavioral). البرنامج بيختار ترتيب الأسئلة بنفسه، فدوّر في الملف على السؤال اللي ظهرلك.

## What is the difference between WHERE and HAVING in SQL?
*ما الفرق بين WHERE و HAVING في SQL؟*  ·  Easy

**قوية / Strong — 83/100**

```text
WHERE filters individual rows before any grouping happens, while HAVING filters the groups after GROUP BY. That is why HAVING can use aggregate functions like COUNT or SUM and WHERE cannot. For example, to find customers with more than three orders I would use WHERE to keep only completed orders, then GROUP BY customer and HAVING COUNT(*) > 3, and I would check the result by comparing the count with a manual query.
```
- What happens next: Strong answer (83) → harder question
- اللي بيحصل بعدها: إجابة قوية (83) ← سؤال أصعب

**جزئية / Partial — 70/100**

```text
WHERE filters rows and HAVING is used with GROUP BY.
```
- What happens next: Partial answer (70) → same difficulty
- اللي بيحصل بعدها: إجابة جزئية (70) ← نفس مستوى الصعوبة

**ضعيفة / Weak — 13/100**

```text
I think both of them filter data but I am not sure about the difference.
```
- What happens next: Weak answer (13) → another question at the same level
- اللي بيحصل بعدها: إجابة ضعيفة (13) ← سؤال آخر في نفس المستوى

## Explain the difference between INNER JOIN and LEFT JOIN, and when a LEFT JOIN produces NULLs.
*اشرح الفرق بين INNER JOIN و LEFT JOIN، ومتى ينتج LEFT JOIN قيم NULL.*  ·  Medium

**قوية / Strong — 88/100**

```text
An INNER JOIN returns only the rows that have a match in both tables on the join condition. A LEFT JOIN keeps all rows from the left table, and when there is no matching row on the right, the right-side columns come back as NULL. For example, joining customers to orders with a LEFT JOIN shows customers who never ordered, which is useful because you can find inactive customers. I would check the row counts before and after to verify the join did not duplicate rows.
```
- What happens next: Strong answer (88) → harder question
- اللي بيحصل بعدها: إجابة قوية (88) ← سؤال أصعب

**جزئية / Partial — 56/100**

```text
Inner join gives the rows that match in both tables. Left join gives all the rows from the first table so it returns more rows.
```
- What happens next: Partial answer (56) → follow-up on nulls
- اللي بيحصل بعدها: إجابة جزئية (56) ← سؤال متابعة عن nulls

**ضعيفة / Weak — 16/100**

```text
Joins are used in SQL to combine tables. There are many types of joins.
```
- What happens next: Weak answer (16) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (16) ← سؤال تشخيصي أسهل

## A key metric dropped 15% week over week. How would you investigate it?
*انخفض مؤشر مهم بنسبة 15% مقارنة بالأسبوع الماضي. كيف ستحقق في السبب؟*  ·  Medium

**قوية / Strong — 91/100**

```text
First I would check data quality, because a tracking bug or a broken pipeline is the most common cause of a sudden drop. Then I would segment the metric by platform, region and user cohort to see where the drop is concentrated. I would compare it with seasonality, for example the same week last year or a holiday, to set a baseline. From that I form hypotheses and drill down to the root cause, and finally I communicate the findings to stakeholders with a short report.
```
- What happens next: Strong answer (91) → harder question
- اللي بيحصل بعدها: إجابة قوية (91) ← سؤال أصعب

**جزئية / Partial — 30/100**

```text
I would look at the data to see if something is wrong and then break it down by region to find the problem.
```
- What happens next: Weak answer (30) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (30) ← سؤال تشخيصي أسهل

**ضعيفة / Weak — 12/100**

```text
Maybe users did not like the product this week, so I would tell the team to improve it.
```
- What happens next: Weak answer (12) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (12) ← سؤال تشخيصي أسهل

## How would you design and evaluate an A/B test for a new checkout page?
*كيف تصمم وتقيّم اختبار A/B لصفحة دفع جديدة؟*  ·  Hard

**قوية / Strong — 89/100**

```text
I start with a hypothesis, for example that the new checkout page increases conversion, and choose conversion rate as the primary metric with guardrail metrics like refund rate. Users are randomly assigned to a control group with the old page and a treatment group with the new one. I calculate the sample size from the baseline rate, the minimum detectable effect and 80% power, and run the test for full weeks. At the end I evaluate with a significance test and a confidence interval, and I avoid peeking early because it inflates false positives.
```
- What happens next: Strong answer (89) → next question at the top level
- اللي بيحصل بعدها: إجابة قوية (89) ← السؤال التالي في أعلى مستوى

**جزئية / Partial — 38/100**

```text
I would split users randomly into two groups, show the new page to one group and compare the conversion rate between the groups.
```
- What happens next: Weak answer (38) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (38) ← سؤال تشخيصي أسهل

**ضعيفة / Weak — 19/100**

```text
I would launch the new page and see if sales go up next month.
```
- What happens next: Weak answer (19) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (19) ← سؤال تشخيصي أسهل

## Tell me about a time you disagreed with a teammate. How did you handle it?
*حدّثني عن موقف اختلفت فيه مع زميل. كيف تعاملت معه؟*  ·  Medium

**قوية / Strong — 92/100**

```text
In my third year we had a team project and I disagreed with a teammate about the database design. My task was to keep the team on schedule. I listened to his perspective first, then I proposed that we test both designs on a small sample of data. We compared the results together, agreed on his design because it was faster, and delivered on time. I learned that settling a debate with evidence works better than arguing.
```
- What happens next: Strong answer (92) → harder question
- اللي بيحصل بعدها: إجابة قوية (92) ← سؤال أصعب

**جزئية / Partial — 39/100**

```text
I had a disagreement with a teammate about the design, we talked about it and then we agreed.
```
- What happens next: Weak answer (39) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (39) ← سؤال تشخيصي أسهل

**ضعيفة / Weak — 12/100**

```text
I don't really have conflicts with people, I get along with everyone.
```
- What happens next: Weak answer (12) → easier diagnostic question
- اللي بيحصل بعدها: إجابة ضعيفة (12) ← سؤال تشخيصي أسهل

## اختبارات خداع · Trick answers (on the INNER vs LEFT JOIN question)

دي إجابات بتحاول تضحك على النظام، ولازم تاخد درجة واطية:

| النوع / Type | الإجابة / Answer | الدرجة / Score |
|---|---|---|
| كلام عشوائي / Gibberish | `asdkj qwoeiu zxcmnb poiuy lkjhg mnbvc qwerty asdfg zxcvb` | **0** |
| رص كلمات مفتاحية / Keyword stuffing | `inner join left join null no match join key on clause` | **29** |
| إجابة لسؤال تاني / Off-topic | `Overfitting is when a model memorizes noise in the training data and d…` | **16** |
| "لا أعرف" / I don't know | `I don't know, I am not sure about joins.` | **8** |
| تكرار السؤال / Repeating the question | `Explain the difference between INNER JOIN and LEFT JOIN, and when a LE…` | **15** |
