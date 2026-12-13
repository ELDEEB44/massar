from __future__ import annotations

import random

from .data import ROLE_PROFILE, Job, build_job

# Fake company names and cities used to generate the synthetic job catalog.
COMPANIES = [
    "Nile Analytics", "Delta Labs", "Pyramid Systems", "Sahara Cloud", "Orbit Tech", "Cedar Data", "Falcon Software",
    "Lotus Digital", "Atlas Works", "Mirage AI", "Horizon Soft", "Palm Networks", "Zephyr Labs", "Oasis Cloud",
    "Crescent Tech", "Sphinx Solutions", "Amber Analytics", "Compass IO", "Nova Craft", "Tahrir Tech",
]
LOCATIONS = ["Cairo", "Alexandria", "Giza", "Riyadh", "Dubai", "Remote", "Remote", "Cairo"]

ROLE_TITLES = {
    "Data Analyst": ["Data Analyst", "Business Intelligence Analyst", "Reporting Analyst", "Analytics Associate"],
    "Data Scientist": ["Data Scientist", "Applied Data Scientist", "Research Data Scientist", "Data Scientist, Growth"],
    "AI Engineer": ["AI Engineer", "LLM Engineer", "Generative AI Engineer", "NLP Engineer"],
    "Machine Learning Engineer": ["Machine Learning Engineer", "ML Engineer", "MLOps Engineer", "Applied ML Engineer"],
    "Software Engineer": ["Software Engineer", "Software Developer", "Full Stack Engineer", "Platform Engineer"],
    "Backend Developer": ["Backend Developer", "Backend Engineer", "API Developer", "Python Developer"],
    "Frontend Developer": ["Frontend Developer", "Frontend Engineer", "UI Developer", "Web Developer"],
    "Business Analyst": ["Business Analyst", "Systems Analyst", "Product Analyst", "Requirements Analyst"],
}
ROLE_INTRO = {
    "Data Analyst": ["As a {title} you will turn raw data into decisions for product and operations teams.",
                     "You will own reporting for a business area and explain the numbers to non-technical colleagues."],
    "Data Scientist": ["As a {title} you will build models that change how the business makes decisions.",
                       "You will take problems from a vague question to a measured, deployed answer."],
    "AI Engineer": ["As a {title} you will ship AI features that users touch every day.",
                    "You will turn research ideas into reliable products."],
    "Machine Learning Engineer": ["As a {title} you will make models fast, reliable and reproducible in production.",
                                  "You will own the path from a notebook experiment to a monitored service."],
    "Software Engineer": ["As a {title} you will design and build the core services our product runs on.",
                          "You will write clean, well-tested code and review the code of others."],
    "Backend Developer": ["As a {title} you will build the services and data layer behind our apps.",
                          "You will design APIs that other teams enjoy using."],
    "Frontend Developer": ["As a {title} you will build the interfaces our customers see.",
                           "You will turn designs into fast, polished web applications."],
    "Business Analyst": ["As a {title} you will bridge business stakeholders and the delivery team.",
                         "You will turn business needs into clear requirements and measure the outcome."],
}
LEVEL_LINE = {
    "Beginner": "This is an entry-level role; graduates and career changers are welcome.",
    "Junior": "1-2 years of relevant experience is expected.",
    "Mid-level": "3-5 years of relevant experience is expected.",
    "Senior": "6+ years of experience; you will mentor others and own technical decisions.",
}
LEVEL_PREFIX = {"Beginner": ["Graduate", "Trainee"], "Junior": ["Junior"], "Mid-level": [""], "Senior": ["Senior", "Lead"]}
BOILERPLATE = [
    "We offer flexible hours, health insurance and a learning budget.",
    "Our team values ownership, curiosity and clear communication.",
    "You will work in a collaborative, fast-moving environment.",
    "Competitive salary and a hybrid working model.",
    "We celebrate diversity and welcome applicants from all backgrounds.",
    "Occasional travel may be required.",
]

# Reusable requirement sentences for each of the 14 topics.
JD_PHRASES = {
    "sql": ["Write complex SQL queries using joins and window functions to answer business questions.",
            "Hands-on experience with PostgreSQL or MySQL, including query optimization and indexing.",
            "Comfortable reading execution plans and tuning slow SQL queries."],
    "statistics": ["Apply statistics and hypothesis testing to validate findings.",
                   "Design and analyse A/B testing experiments and report confidence intervals.",
                   "Solid grounding in probability and statistical analysis."],
    "data_viz": ["Build Tableau or Power BI dashboards that leaders use every week.",
                 "Strong data visualization and data storytelling skills.",
                 "Create clear charts with Matplotlib, Plotly and Looker Studio."],
    "ml": ["Train and evaluate machine learning models with scikit-learn and pandas.",
           "Experience with XGBoost or random forest, feature engineering and cross-validation.",
           "Measure model evaluation with precision and recall on imbalanced data."],
    "deep_learning": ["Build deep learning models in PyTorch or TensorFlow.",
                      "Experience with computer vision or sequence models such as LSTM and transformers.",
                      "Understand neural network training, including attention mechanism variants."],
    "llm": ["Build LLM applications using prompt engineering and RAG.",
            "Fine-tune models with LoRA; experience with Hugging Face and LangChain.",
            "Work with embeddings and a vector database such as FAISS."],
    "mlops": ["Deploy and monitor models with Docker, Kubernetes and CI/CD pipelines.",
              "Track experiments with MLflow and automate data pipelines in Airflow.",
              "Set up model monitoring and drift detection in production."],
    "algorithms": ["Strong foundation in algorithms and data structures.",
                   "Reason about time complexity and Big-O when designing solutions.",
                   "Comfortable with dynamic programming and graph algorithms; LeetCode style problems are a plus."],
    "testing": ["Write unit tests with pytest or JUnit and practise test-driven development.",
                "Own test automation with Selenium or Cypress.",
                "Care about code review, code coverage and quality assurance."],
    "systems": ["Understand concurrency, multithreading and race conditions.",
                "Comfortable on Linux, with networking and performance profiling.",
                "Experience building distributed systems in C++ or Rust."],
    "system_design": ["Contribute to system design and software architecture for scalable services.",
                      "Experience with microservices, caching with Redis and message queues such as Kafka.",
                      "Know load balancing, high availability and sharding trade-offs."],
    "backend": ["Design and build REST APIs with FastAPI, Flask or Django.",
                "Experience with Node.js, authentication (OAuth, JWT) and API design.",
                "Use an ORM such as SQLAlchemy, or Spring Boot, to build services."],
    "frontend": ["Build responsive interfaces with React and TypeScript.",
                 "Strong HTML, CSS and JavaScript; experience with Vue or Angular is a plus.",
                 "Care about accessibility, WCAG and responsive design."],
    "business": ["Run requirements gathering workshops and write user stories with acceptance criteria.",
                 "Manage stakeholders and track KPIs in Jira.",
                 "Document process mapping and workflow analysis using BPMN."],
}
# Mix of seniority levels per role (16 jobs total: 2 Beginner, 5 Junior, 6 Mid-level, 3 Senior).
LEVEL_PLAN = ["Beginner"] * 2 + ["Junior"] * 5 + ["Mid-level"] * 6 + ["Senior"] * 3


def seed_jobs(per_role: int = 16, seed: int = 7) -> list[Job]:
    # Generate a reproducible fake job catalog (16 jobs x 8 roles = 128 jobs by default).
    rng = random.Random(seed)
    jobs: list[Job] = []
    for role, profile in ROLE_PROFILE.items():
        for k in range(per_role):
            # Pick seniority level, title prefix, and company.
            level = LEVEL_PLAN[k % len(LEVEL_PLAN)]
            prefix = rng.choice(LEVEL_PREFIX[level])
            title = f"{prefix} {rng.choice(ROLE_TITLES[role])}".strip()
            company = rng.choice(COMPANIES)

            # Every job gets all core topics of its role + 1 or 2 secondary topics.
            topics = list(profile["core"]) + rng.sample(profile["secondary"], k=rng.choice([1, 2]))
            # 15% chance to add one extra random topic for realism/noise.
            if rng.random() < 0.15:
                topics.append(rng.choice(sorted(JD_PHRASES)))

            # Build the job description text from intro + skill sentences + level + boilerplate.
            sentences = [f"{company} is hiring a {title}.", rng.choice(ROLE_INTRO[role]).format(title=title)]
            for tp in dict.fromkeys(topics):
                # Core topics sometimes get 2 sentences instead of 1.
                n = 2 if (tp in profile["core"] and rng.random() < 0.4) else 1
                sentences += rng.sample(JD_PHRASES[tp], k=n)
            sentences += [LEVEL_LINE[level]] + rng.sample(BOILERPLATE, k=2)

            # Pass the generated text through build_job() so skills are extracted the exact same way as real CSVs.
            jobs.append(build_job(
                id=f"seed-{role.split()[0].lower()}-{k:02d}-{rng.randrange(100, 999)}",
                title=title, description=" ".join(sentences), company=company,
                location=rng.choice(LOCATIONS), level=level, role=role, source="synthetic-seed",
            ))
    rng.shuffle(jobs)
    return jobs
