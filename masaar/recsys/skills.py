from __future__ import annotations

import math
import re
from collections import Counter

from ..question_bank import TOPICS

# Keep only technical topics (drop soft-skill topics like behavioral/hr).
TECH_TOPICS: list[str] = [t for t in TOPICS if t not in ("behavioral", "hr")]

# Dictionary of all 14 topics -> canonical skill name -> possible ways it's written in text.
# Words starting with "=" (like "=RAG") must match exact uppercase/lowercase.
LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "sql": {
        "SQL": ("sql",),
        "PostgreSQL": ("postgresql", "postgres"),
        "MySQL": ("mysql",),
        "Window functions": ("window function", "window functions"),
        "Joins": ("joins", "inner join", "left join", "outer join"),
        "Query optimization": ("query optimization", "query optimisation", "execution plan", "indexing"),
    },
    "statistics": {
        "Statistics": ("statistics", "statistical analysis", "statistical"),
        "Hypothesis testing": ("hypothesis test", "hypothesis testing", "p-value", "significance test"),
        "A/B testing": ("a/b test", "a/b testing", "ab testing", "controlled experiment", "experimentation"),
        "Probability": ("probability", "bayesian"),
        "Regression analysis": ("regression analysis", "linear regression", "confidence interval"),
    },
    "data_viz": {
        "Tableau": ("tableau",),
        "Power BI": ("power bi", "powerbi"),
        "Dashboards": ("dashboard",),
        "Data visualization": ("data visualization", "data visualisation", "data storytelling"),
        "Matplotlib": ("matplotlib", "seaborn", "plotly"),
        "Looker": ("looker", "looker studio"),
    },
    "ml": {
        "Machine learning": ("machine learning",),
        "Scikit-learn": ("scikit-learn", "sklearn"),
        "Gradient boosting": ("xgboost", "lightgbm", "gradient boosting", "random forest"),
        "Feature engineering": ("feature engineering",),
        "Model evaluation": ("cross-validation", "cross validation", "model evaluation", "precision and recall"),
        "Pandas": ("pandas", "numpy"),
    },
    "deep_learning": {
        "Deep learning": ("deep learning", "neural network"),
        "PyTorch": ("pytorch",),
        "TensorFlow": ("tensorflow", "keras"),
        "Computer vision": ("computer vision", "cnn", "image classification"),
        "Transformers": ("transformer", "attention mechanism"),
        "Sequence models": ("lstm", "rnn", "sequence model"),
    },
    "llm": {
        "LLMs": ("llm", "large language model"),
        "Prompt engineering": ("prompt engineering", "prompt design", "few-shot"),
        "RAG": ("=RAG", "retrieval-augmented generation", "retrieval augmented generation"),
        "Fine-tuning": ("fine-tuning", "fine tuning", "lora", "qlora"),
        "Embeddings": ("embedding", "vector database", "faiss"),
        "LLM frameworks": ("langchain", "llamaindex", "hugging face", "huggingface", "openai api"),
    },
    "mlops": {
        "MLOps": ("mlops", "model deployment", "model serving"),
        "Docker": ("docker", "container"),
        "Kubernetes": ("kubernetes", "k8s"),
        "CI/CD": ("ci/cd", "continuous integration", "github actions"),
        "MLflow": ("mlflow", "experiment tracking", "model registry"),
        "Data pipelines": ("airflow", "data pipeline", "etl"),
        "Monitoring": ("model monitoring", "drift detection", "observability"),
    },
    "algorithms": {
        "Algorithms": ("algorithm",),
        "Data structures": ("data structure",),
        "Complexity analysis": ("big-o", "time complexity", "complexity analysis"),
        "Dynamic programming": ("dynamic programming", "graph algorithm"),
        "Competitive programming": ("leetcode", "competitive programming", "coding challenges"),
    },
    "testing": {
        "Unit testing": ("unit test", "pytest", "junit", "jest"),
        "Test automation": ("test automation", "selenium", "cypress", "end-to-end test"),
        "TDD": ("tdd", "test-driven"),
        "Code review": ("code review", "code coverage", "quality assurance"),
    },
    "systems": {
        "Concurrency": ("concurrency", "multithreading", "multi-threading", "race condition", "thread safety"),
        "Distributed systems": ("distributed system",),
        "Linux": ("linux", "unix", "bash"),
        "Networking": ("networking", "tcp/ip", "http protocol"),
        "Performance profiling": ("performance profiling", "profiling", "performance tuning"),
        "C++": ("c++", "rust", "golang"),
    },
    "system_design": {
        "System design": ("system design", "software architecture", "architecture design"),
        "Scalability": ("scalability", "scalable system", "high availability", "sharding"),
        "Microservices": ("microservice",),
        "Caching": ("caching", "redis", "memcached"),
        "Message queues": ("kafka", "rabbitmq", "message queue"),
        "Load balancing": ("load balancing", "load balancer"),
    },
    "backend": {
        "REST APIs": ("rest api", "restful", "api design"),
        "FastAPI": ("fastapi", "flask"),
        "Django": ("django",),
        "Node.js": ("node.js", "nodejs", "express.js"),
        "Authentication": ("authentication", "oauth", "jwt"),
        "ORM": ("orm", "sqlalchemy", "hibernate"),
        "Java/Spring": ("spring boot", "=Spring"),
    },
    "frontend": {
        "React": ("=React", "reactjs", "react.js", "next.js", "nextjs"),
        "JavaScript": ("javascript", "typescript"),
        "HTML/CSS": ("html", "css", "tailwind"),
        "Vue/Angular": ("vue", "angular", "svelte"),
        "Responsive design": ("responsive design", "mobile-first"),
        "Accessibility": ("accessibility", "wcag"),
    },
    "business": {
        "Requirements gathering": ("requirements gathering", "business requirements", "requirement elicitation"),
        "Stakeholder management": ("stakeholder",),
        "User stories": ("user stories", "user story", "product backlog", "acceptance criteria"),
        "Process mapping": ("process mapping", "process modelling", "bpmn", "workflow analysis"),
        "KPIs": ("kpi", "business metrics"),
        "Agile": ("agile", "scrum", "jira"),
    },
}

# Reverse lookup: skill name -> which topic it belongs to (e.g. "PostgreSQL" -> "sql").
SKILL_TOPIC: dict[str, str] = {skill: topic for topic, skills in LEXICON.items() for skill in skills}
# Flat list of all 82 skill names.
ALL_SKILLS: list[str] = list(SKILL_TOPIC)


def _compile() -> list[tuple[str, re.Pattern]]:
    # Build one whole-word regex per skill ("=Word" means exact case match).
    out = []
    for skills in LEXICON.values():
        for skill, aliases in skills.items():
            parts = [
                (re.escape(a[1:]) + r"s?") if a.startswith("=") else f"(?i:{re.escape(a)}s?)"
                for a in sorted(aliases, key=len, reverse=True)
            ]
            out.append((skill, re.compile(r"(?<![A-Za-z0-9+#])(?:" + "|".join(parts) + r")(?![A-Za-z0-9+#])")))
    return out


_PATTERNS = _compile()


def extract_skills(text: str) -> Counter:
    # Count how many times each skill appears in the text.
    if not text:
        return Counter()
    return Counter({skill: n for skill, pat in _PATTERNS if (n := len(pat.findall(text)))})


def topic_strength(counts: Counter) -> dict[str, float]:
    # Turn skill counts into a 0..1 topic score (each skill capped at 3 mentions).
    distinct, mentions = Counter(), Counter()
    for skill, n in counts.items():
        topic = SKILL_TOPIC[skill]
        distinct[topic] += 1
        mentions[topic] += min(n, 3)
    return {
        t: round(1 - math.exp(-(0.6 * distinct[t] + 0.2 * (mentions[t] - distinct[t]))), 3)
        for t in distinct
    }


def skills_in_topic(topic: str) -> list[str]:
    # Return the list of skill names belonging to a given topic.
    return list(LEXICON.get(topic, {}))
