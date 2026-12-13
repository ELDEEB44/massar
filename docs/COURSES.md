# Level-based course recommender

Code: `masaar/recsys/courses.py`. Tests: `tests/test_courses.py`. API: `POST /api/courses/recommend`, `POST /api/courses/feedback`. Page: **Courses** in the web app.

It answers one question: *given what we know about this student, which of the 47 free courses should they take next?*

## 1. Place the student (per topic, not one global level)

Each of the 16 topics gets a proficiency `p` in 0..1, from the strongest evidence available:

| Source | How `p` is set | Label in the UI |
|---|---|---|
| Interview | `UserProfile.proficiency()` (interview score blended with the CV claim) | proven in an interview |
| Interview + level check | 75 % interview, 25 % self-rating | interview and your rating |
| Level check only | New 0.0, Basics 0.2, Comfortable 0.5, Could teach 0.8 | your rating |
| Level check + CV | 60 % self-rating, 40 % discounted CV claim | your rating and CV |
| CV only | CV strength × 0.75 (a claim is not proof) | from your CV |
| Nothing | prior from experience (Beginner 0, Junior 0.1, Mid 0.4, Senior 0.5) | not known yet |

`p` maps to a band: **Beginner** below 0.35, **Intermediate** below 0.65, **Advanced** above. On the level map the stations sit at those thresholds, so passing a station means you have reached that level.

## 2. Weigh what matters

`importance(t)` takes the maximum of:
- the target role: core topics 1.0, secondary 0.6 (`ROLE_PROFILE`);
- the top-10 job recommendations from the hybrid recommender: requirement weight / rank, normalised (× 0.5 when a target role is set, × 1.0 otherwise; cold-start profiles skip this, since popularity-ranked jobs say nothing about the student);
- weak interview topics (score < 70): 0.7 to 1.0;
- behavioral and HR: 0.25 floor.

`need(t) = importance(t) × (1 − 0.85 p)`: important topics you are weak in come first.

## 3. Score each course

```
fit(user band, course level) = 1.0 same band, 0.6 one up, 0.25 one down, 0.08 two up, 0.03 two down, 0.7 "All levels"
base   = max_t need(t)·fit(t)  +  0.25 · (next two topics)
base  ×= 0.5 + 0.5 · share of the course's topics the student needs     (no PyTorch course for an analyst's ML gap)
score  = base × language (1.15 preferred, 0.6 other non-English) × trust (0.9 if link unverified) × pace (0.8–1.0 vs. weekly hours)
```

Same-band courses win, one-step stretches come next, and review courses sink. That is the zone of proximal development as a scoring rule.

## 4. Diversify and explain

MMR (λ = 0.7) on topic Jaccard similarity plus a same-target penalty, so eight recommendations cover several gaps instead of eight SQL courses. Every recommendation carries structured reasons (`need`, `level`, `time`, `also`, `language`), which the UI turns into sentences in English or Arabic.

**Learning paths:** for the top four needed topics, one course per band (Beginner, Intermediate, Advanced) marked *behind you / your stop / next*, with no course used twice.

## 5. Closed loop

- **Too easy:** your band becomes at least one above the course's band. **Too hard:** at most one below. **Just right:** no change. The result is stored as a self-rating, so the next request re-places you.
- **I finished it:** the course is excluded from future recommendations.
- **Interview → profile:** "Add this to my profile" on a report writes interview evidence, which outranks CV claims in step 1.

## Limits

- 47 courses; some topics have no course at some bands (shown as "No course at this stop in the catalogue yet").
- The weights above are hand-set and checked by tests on personas (beginner analyst, advanced analyst, focus mode, feedback), not learned from real students. No offline accuracy number is claimed.
