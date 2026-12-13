from __future__ import annotations

from dataclasses import dataclass, field

ROLES = [
    "Data Analyst",
    "Data Scientist",
    "AI Engineer",
    "Machine Learning Engineer",
    "Software Engineer",
    "Backend Developer",
    "Frontend Developer",
    "Business Analyst",
]
LEVELS = ["Beginner", "Junior", "Mid-level", "Senior"]
KINDS = ["Technical", "Behavioral", "Mixed", "HR"]
DIFFICULTY_ORDER = ["Easy", "Medium", "Hard"]

TOPIC_LABELS = {
    "sql": "SQL",
    "statistics": "Statistics & experimentation",
    "data_viz": "Data visualisation",
    "ml": "Machine learning",
    "deep_learning": "Deep learning",
    "llm": "Large language models",
    "mlops": "ML in production",
    "algorithms": "Algorithms & data structures",
    "testing": "Testing",
    "systems": "Concurrency & systems",
    "system_design": "System design",
    "backend": "Backend & APIs",
    "frontend": "Frontend",
    "business": "Business analysis",
    "behavioral": "Behavioral (STAR)",
    "hr": "HR & motivation",
}
TOPICS = list(TOPIC_LABELS)


@dataclass(frozen=True)
class Concept:
    name: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    id: str
    role: str | None
    kind: str
    difficulty: str
    topic: str
    text: str
    concepts: tuple[Concept, ...]
    reference: str
    source: str = "bank"
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "role": self.role, "kind": self.kind, "difficulty": self.difficulty,
            "topic": self.topic, "text": self.text, "reference": self.reference, "source": self.source,
            "concepts": [{"name": c.name, "patterns": list(c.patterns)} for c in self.concepts],
            "meta": dict(self.meta),
        }

    @staticmethod
    def from_dict(d: dict) -> "Question":
        return Question(
            id=d["id"], role=d.get("role"), kind=d["kind"], difficulty=d["difficulty"], topic=d["topic"],
            text=d["text"], reference=d.get("reference", ""), source=d.get("source", "bank"),
            concepts=tuple(Concept(c["name"], tuple(c["patterns"])) for c in d.get("concepts", [])),
            meta=dict(d.get("meta", {})),
        )


def parse_concepts(spec: str) -> tuple[Concept, ...]:
    out = []
    for part in spec.split(";"):
        if not part.strip():
            continue
        name, pats = part.split(":", 1)
        out.append(Concept(name.strip(), tuple(p.strip().lower() for p in pats.split("|") if p.strip())))
    return tuple(out)


STAR = (
    "situation: situation|context|when i was|at the time|during|while working|in my; "
    "task: task|goal|responsib|my role|needed to|had to|was asked; "
    "action: i decided|i built|i did|i talked|i organi|i created|i wrote|i proposed|i asked|i spent|i set up|i split|i scheduled|i learned|i read|i took; "
    "result: result|outcome|impact|improv|deliver|reduc|increas|succe|finished|shipped|on time; "
    "reflection: learned|next time|lesson|would do differently|taught me|now i"
)

_RAW: list[tuple[str, str | None, str, str, str, str, str, str]] = [
    ("da-e1", "Data Analyst", "technical", "Easy", "sql",
     "What is the difference between WHERE and HAVING in SQL?",
     "row filtering: where|before group|individual rows|row level|each row; group filtering: having|after group|filters groups|grouped; aggregates: aggregat|count|sum|avg|group by",
     "WHERE filters individual rows before grouping happens, while HAVING filters groups after GROUP BY, so HAVING can use aggregate functions such as COUNT or SUM."),
    ("da-e2", "Data Analyst", "technical", "Easy", "data_viz",
     "How do you choose between a bar chart and a line chart?",
     "categories: categor|compare groups|discrete|compar; trends over time: over time|trend|continuous|time series; audience: audience|message|clear|readab|stakeholder",
     "A bar chart compares discrete categories, while a line chart shows a trend over continuous time. The choice depends on the message the audience needs to read clearly."),
    ("da-m1", "Data Analyst", "technical", "Medium", "sql",
     "Explain the difference between INNER JOIN and LEFT JOIN, and when a LEFT JOIN produces NULLs.",
     "inner join: inner join|only matching|in both tables|matching rows; left join: left join|all rows from the left|every row from the left|keeps all; nulls: null|no match|missing; join condition: join key|on clause|join condition|foreign key|matching key",
     "An INNER JOIN returns only rows that match in both tables. A LEFT JOIN keeps all rows from the left table, and when there is no match on the join key the right-side columns are NULL."),
    ("da-m2", "Data Analyst", "technical", "Medium", "statistics",
     "A key metric dropped 15% week over week. How would you investigate it?",
     "data quality: data quality|tracking|pipeline|bug|logging|instrument; segmentation: segment|break down|by region|by platform|cohort|by device; seasonality: seasonal|holiday|baseline|same week last year|normal variation; root cause: root cause|hypothes|drill down|narrow; communication: stakeholder|report|communicat|share",
     "First I would check data quality and tracking for a pipeline bug. Then segment the drop by platform, region and cohort, compare against seasonality and a baseline, form hypotheses to find the root cause, and communicate findings to stakeholders."),
    ("da-h1", "Data Analyst", "technical", "Hard", "sql",
     "How would you calculate a 7-day rolling average of daily revenue in SQL, and which edge cases matter?",
     "window function: window function|over (|over(|avg(|partition; frame: rows between|preceding|frame|range between; missing days: missing days|gaps|calendar|date spine|days with no; ordering: order by",
     "Use a window function: AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW). Missing days must be filled with a calendar or date spine first, otherwise the frame covers more than seven days, and the first six days have partial windows."),
    ("da-h2", "Data Analyst", "technical", "Hard", "statistics",
     "How would you design and evaluate an A/B test for a new checkout page?",
     "hypothesis and metric: hypothes|primary metric|conversion|success metric; randomisation: random|control|treatment; sample size: sample size|power|minimum detectable|duration; significance: p-value|significan|confidence interval; pitfalls: peeking|novelty|multiple testing|guardrail",
     "Define a hypothesis and a primary metric such as conversion, randomly split users into control and treatment, compute the sample size from power and the minimum detectable effect, then evaluate with a significance test and confidence interval while avoiding peeking and novelty effects."),
    ("ds-e1", "Data Scientist", "technical", "Easy", "ml",
     "What is overfitting and how can you detect it?",
     "memorising noise: memoriz|noise|training data too well|fits the training; generalisation: generaliz|unseen|new data|validation; detection: validation error|learning curve|gap|training error|test error; remedies: regulariz|more data|simpler model|early stopping|cross-validation|dropout",
     "Overfitting is when a model memorises noise in the training data and fails to generalise to unseen data. You detect it by a gap between low training error and high validation error, and reduce it with regularisation, more data, a simpler model or early stopping."),
    ("ds-e2", "Data Scientist", "technical", "Easy", "statistics",
     "What is the difference between correlation and causation?",
     "correlation: correlat|associat|move together|relationship; causation: caus|effect|one changes the other; confounders: confound|third variable|lurking|hidden factor; experiments: experiment|randomi|a/b|controlled",
     "Correlation means two variables move together; causation means changing one causes the other to change. A confounder can create correlation without causation, which is why randomised experiments are used to establish cause."),
    ("ds-m1", "Data Scientist", "technical", "Medium", "ml",
     "Explain the bias-variance trade-off.",
     "bias: bias|underfit|too simple; variance: variance|overfit|sensitive to; trade-off: trade-off|tradeoff|balance|total error|sweet spot; complexity: complex|capacity|regulariz|flexib",
     "Bias is error from a model that is too simple and underfits; variance is error from a model that is too sensitive to the training data and overfits. Increasing model complexity lowers bias but raises variance, so we balance them to minimise total error."),
    ("ds-m2", "Data Scientist", "technical", "Medium", "ml",
     "How do you handle an imbalanced classification dataset?",
     "metrics: precision|recall|f1|auc|accuracy is misleading|confusion matrix; resampling: oversampl|undersampl|smote|resampl; class weights: class weight|weighted loss|cost-sensitive|penaliz; threshold: threshold",
     "Accuracy is misleading, so I use precision, recall, F1 or PR-AUC. Then I try resampling such as oversampling or SMOTE, class weights in the loss, and tune the decision threshold."),
    ("ds-h1", "Data Scientist", "technical", "Hard", "ml",
     "How do you prevent data leakage in a machine learning pipeline?",
     "split first: split before|split the data first|train test split|before preprocessing|hold out; fit on train only: fit on the training|fit only on|only on training|transform the test; time ordering: time-based|temporal|future data|chronolog; target leakage: target leak|uses the label|after the event|post-event; pipelines: pipeline|cross-validation",
     "Split the data before any preprocessing, fit scalers and encoders only on the training set and transform the test set, use time-based splits for temporal data, remove features that use information from after the event (target leakage), and wrap steps in a pipeline used inside cross-validation."),
    ("ds-h2", "Data Scientist", "technical", "Hard", "ml",
     "Walk me through building and validating a churn prediction model end to end.",
     "label definition: define churn|label|definition|inactive for; features: feature|tenure|usage|engineering; validation: cross-validation|holdout|time-based split|validation; metrics: precision|recall|auc|lift; action and monitoring: deploy|monitor|retention|campaign|business action",
     "Define churn precisely as the label, engineer features such as tenure and usage, validate with a time-based split, measure precision, recall and lift, then deploy the model, connect it to a retention action and monitor it."),
    ("ai-e1", "AI Engineer", "technical", "Easy", "llm",
     "What is a token in a large language model, and why does tokenisation matter?",
     "subword units: subword|sub-word|word piece|bpe|byte pair|piece of a word|part of a word; ids and vocabulary: vocabular|id|integer|embedding; context and cost: context window|cost|limit|length|price; languages: language|arabic|rare words|unknown words",
     "A token is a sub-word unit produced by a tokeniser such as BPE and mapped to an integer id in the vocabulary. Tokenisation matters because the context window and cost are measured in tokens, and some languages or rare words need many more tokens."),
    ("ai-e2", "AI Engineer", "technical", "Easy", "llm",
     "What does the temperature parameter do when generating text?",
     "scales logits: logit|softmax|divid|scale; low temperature: low temperature|lower temperature|deterministic|greedy|focused|predictable; high temperature: high temperature|higher temperature|random|divers|creative; use case: use case|factual|creative writing|code",
     "Temperature divides the logits before the softmax. A low temperature makes the distribution sharper and output more deterministic, close to greedy decoding; a high temperature flattens it and gives more random, diverse text, so factual tasks use low values and creative writing higher ones."),
    ("ai-m1", "AI Engineer", "technical", "Medium", "llm",
     "Explain how retrieval-augmented generation (RAG) works.",
     "embeddings: embedding|vector|encode; retrieval: retriev|search|top-k|similar documents|nearest; index: vector database|vector store|index|faiss|chunk; augmented prompt: context|prompt|inject|pass the documents; grounding: hallucinat|ground|cite|source",
     "Documents are chunked and embedded into a vector store. At query time the question is embedded, the top-k most similar chunks are retrieved and added to the prompt as context, so the LLM grounds its answer in sources and hallucinates less."),
    ("ai-m2", "AI Engineer", "technical", "Medium", "deep_learning",
     "What is self-attention in a Transformer?",
     "query key value: query|key|value|qkv; similarity scores: dot product|score|similar; softmax weights: softmax|weight|normaliz|sum to one; scaling: square root|sqrt|scale|d_k; context: context|every token|other tokens|long-range|each token",
     "Each token is projected to a query, key and value. The dot product of a query with every key gives scores, scaled by the square root of d_k and passed through a softmax to get weights, and the output is the weighted sum of values, so every token can use context from all other tokens."),
    ("ai-h1", "AI Engineer", "technical", "Hard", "llm",
     "How would you evaluate an LLM-powered feature before shipping it?",
     "evaluation set: evaluation set|eval set|test cases|golden|benchmark|dataset; metrics: accuracy|faithful|relevance|rubric|metric; human review: human|annotat|review|label; model-graded: llm as a judge|llm-as-a-judge|model-graded|judge; monitoring: monitor|regression|production|feedback|a/b",
     "Build an evaluation set of realistic test cases with expected behaviour, score outputs with metrics and a rubric for faithfulness and relevance, combine human review with LLM-as-a-judge, and keep monitoring regressions and user feedback in production."),
    ("ai-h2", "AI Engineer", "technical", "Hard", "deep_learning",
     "What is a Mixture of Experts model, and why does it need a load-balancing loss?",
     "experts: expert; router: router|gating|gate|routing; sparse top-k: top-k|top k|sparse|subset|only a few|only some; load balancing: load balanc|auxiliary|aux loss|collapse|same expert|uneven; efficiency: compute|parameters|efficien|capacity|flops",
     "A Mixture of Experts has several expert networks and a router that sends each token to only the top-k experts, so the model has many parameters but sparse compute. Without an auxiliary load-balancing loss the router collapses onto a few experts, so the loss encourages tokens to spread evenly."),
    ("mle-e1", "Machine Learning Engineer", "technical", "Easy", "mlops",
     "What is the difference between model training and model inference?",
     "training: learn|weights|parameters|gradient|backprop|training; inference: predict|inference|new data|forward pass; resources: gpu|latency|batch|compute|memory; frequency: once|offline|real time|online|every request",
     "Training learns the model weights with gradients over many passes of data, usually offline on GPUs. Inference is a forward pass that predicts on new data, often online per request where latency and memory matter."),
    ("mle-e2", "Machine Learning Engineer", "technical", "Easy", "ml",
     "Why do we split data into training, validation and test sets?",
     "training set: train|fit|learn; validation set: validation|tune|hyperparameter|model selection; test set: test|final|unbiased|unseen; leakage: leak|peek|cheat",
     "The training set fits the model, the validation set is used to tune hyperparameters and select models, and the test set is kept unseen for a final unbiased estimate, so we never leak test information into decisions."),
    ("mle-m1", "Machine Learning Engineer", "technical", "Medium", "mlops",
     "How would you deploy a trained model as a service?",
     "serialisation: serializ|save the model|artifact|onnx|pickle|torchscript; API: api|endpoint|rest|fastapi|flask|grpc; containers: docker|container|kubernetes; scaling: scal|latency|load balanc|replica|autoscal; versioning: version|registry|rollback|canary",
     "Save the model as an artifact, wrap it in an API endpoint with FastAPI, package it in a Docker container, scale it with replicas behind a load balancer while watching latency, and version models in a registry so you can roll back."),
    ("mle-m2", "Machine Learning Engineer", "technical", "Medium", "mlops",
     "What is model drift and how do you detect it?",
     "data drift: data drift|input distribution|covariate|feature distribution; concept drift: concept drift|relationship|label distribution|target changes; monitoring: monitor|dashboard|alert; statistical tests: psi|kl|ks test|population stability|statistical test|divergence; retraining: retrain",
     "Data drift is a change in the input distribution; concept drift is a change in the relationship between inputs and the target. Detect it by monitoring feature and prediction distributions with statistical tests such as PSI or KS, alert on thresholds, and retrain."),
    ("mle-h1", "Machine Learning Engineer", "technical", "Hard", "deep_learning",
     "How would you reduce the inference latency and memory of a large Transformer?",
     "quantisation: quantiz|int8|int4|lower precision|fp16; KV cache: kv cache|key-value cache|cache the keys; distillation: distill|smaller model|student; batching: batch; architecture: prun|gqa|grouped-query|multi-query|flash attention|sparse",
     "Quantise weights to INT8 or INT4, use a KV cache so past keys and values are not recomputed, use grouped-query attention to shrink that cache, batch requests, and consider distillation into a smaller student or pruning."),
    ("mle-h2", "Machine Learning Engineer", "technical", "Hard", "deep_learning",
     "Explain LoRA and why it makes fine-tuning cheaper.",
     "frozen base: freez|frozen|base weights|original weights; low-rank matrices: low-rank|low rank|rank|two small matrices|a and b; few trainable parameters: trainable parameters|fewer parameters|small fraction|only train; memory: memory|gpu|cheaper|storage|optimizer state; merging: merge|adapter|swap",
     "LoRA freezes the base weights and learns a low-rank update as the product of two small matrices A and B, so only a small fraction of parameters is trainable. That cuts GPU memory and optimizer state, and the adapter can be merged into the weights or swapped per task."),
    ("se-e1", "Software Engineer", "technical", "Easy", "algorithms",
     "What is the difference between an array and a linked list?",
     "contiguous memory: contiguous|memory|next to each other; random access: o(1)|constant time|random access|by index|index; insertion and deletion: insert|delet|pointer|o(n)|shift; use cases: use case|when to use|cache|prefer",
     "An array stores elements in contiguous memory so access by index is O(1), but inserting in the middle requires shifting, O(n). A linked list uses pointers so insertion and deletion at a known node are cheap, but access by index is O(n)."),
    ("se-e2", "Software Engineer", "technical", "Easy", "algorithms",
     "What is Big-O notation and why does it matter?",
     "growth rate: grow|input size|scale|as n|function of n; upper bound: worst case|upper bound|asymptotic; examples: o(1)|o(n)|o(log n)|o(n^2)|o(n log n)|linear|quadratic|logarithmic; choosing: compar|efficien|choose|large inputs",
     "Big-O describes how running time or memory grows with input size n, as an asymptotic upper bound such as O(1), O(log n), O(n) or O(n^2). It matters for comparing algorithms and choosing one that stays efficient on large inputs."),
    ("se-m1", "Software Engineer", "technical", "Medium", "testing",
     "How do you write good unit tests?",
     "isolation: isolat|single unit|one thing|independent|one behaviour; test doubles: mock|stub|fake|test double; edge cases: edge case|boundary|null|empty|invalid; readability: arrange|readable|descriptive|given when then|clear name; speed: fast|deterministic|repeatable|ci|automated",
     "A good unit test checks one behaviour in isolation, replaces external dependencies with mocks or stubs, covers edge cases such as empty or invalid input, has a descriptive name with an arrange-act-assert structure, and is fast and deterministic so it runs in CI."),
    ("se-m2", "Software Engineer", "technical", "Medium", "systems",
     "Explain the difference between a process and a thread.",
     "memory space: memory space|separate memory|shared memory|address space|share memory; overhead: overhead|lightweight|heavy|context switch|cheaper; communication: ipc|communicat|lock|race condition|synchroni|mutex; use cases: cpu-bound|i/o|parallel|concurren|gil",
     "A process has its own address space, while threads inside a process share memory. Threads are lighter and cheaper to switch, but shared memory needs locks to avoid race conditions; processes communicate through IPC and suit CPU-bound parallel work."),
    ("se-h1", "Software Engineer", "technical", "Hard", "system_design",
     "Design a URL shortener. What are the key components?",
     "id generation: hash|base62|unique id|counter|collision|short code; storage: database|key-value|storage|table; redirects: redirect|301|302|lookup; caching: cache|redis|memcached; scale: scal|read-heavy|replica|shard|rate limit",
     "Generate a unique short code with a counter encoded in base62 or a hash with collision checks, store the mapping in a key-value database, redirect with a 301 or 302 after a lookup, cache hot links in Redis, and scale the read-heavy path with replicas and sharding."),
    ("se-h2", "Software Engineer", "technical", "Hard", "algorithms",
     "How would you find the 10 most frequent words in a file too large for memory?",
     "counting: hash map|dictionary|count|frequency; heap: heap|priority queue|min-heap; memory limits: memory|stream|chunk|external|disk; distribution: mapreduce|distribut|partition|parallel|shard; complexity: o(n log k)|complexity|log k|linear",
     "Stream the file in chunks, hash-partition words to disk so each partition fits in memory, count each partition with a hash map, and keep a min-heap of size 10, giving O(n log k) time; the same idea scales with MapReduce."),
    ("be-e1", "Backend Developer", "technical", "Easy", "backend",
     "What is the difference between GET and POST in HTTP?",
     "intent: retriev|read|fetch|create|submit|send data; where data goes: body|query string|url|parameters; safety: idempot|safe|side effect; caching: cach|bookmark",
     "GET retrieves data and sends parameters in the URL query string; it is safe, idempotent and cacheable. POST submits data in the request body to create something and has side effects, so it is not idempotent."),
    ("be-e2", "Backend Developer", "technical", "Easy", "backend",
     "What is a REST API?",
     "resources: resource|endpoint|url|noun; HTTP methods: get|post|put|patch|delete|http method|verb; stateless: stateless|no session|each request; representation: status code|json|200|404|representation",
     "A REST API exposes resources at URLs and uses HTTP methods such as GET, POST, PUT and DELETE on them. It is stateless, so each request carries what it needs, and it returns representations like JSON with meaningful status codes."),
    ("be-m1", "Backend Developer", "technical", "Medium", "backend",
     "What is a database index and what are its trade-offs?",
     "faster reads: faster|lookup|search|read|scan; data structure: b-tree|btree|tree|hash index|sorted; write cost: slower write|insert|update|write; storage: storage|space|disk; choosing columns: where clause|selective|column|query pattern|cardinality",
     "An index is a separate structure, usually a B-tree, that makes lookups faster than a full table scan. The trade-off is slower inserts and updates and extra storage, so you index selective columns that match frequent query patterns."),
    ("be-m2", "Backend Developer", "technical", "Medium", "backend",
     "How do you handle authentication in a web API?",
     "tokens and sessions: token|jwt|session|cookie; password storage: hash|bcrypt|salt|argon; transport: https|tls|encrypt; authorisation: authoriz|permission|role|scope; expiry: expir|refresh|revoke|rotate",
     "Store passwords hashed with bcrypt or Argon2 and a salt, authenticate users and issue a session or short-lived JWT over HTTPS, check authorisation separately with roles or scopes, and support expiry, refresh tokens and revocation."),
    ("be-h1", "Backend Developer", "technical", "Hard", "system_design",
     "How would you design a rate limiter for an API?",
     "algorithm: token bucket|leaky bucket|sliding window|fixed window; key: per user|api key|ip|client|per tenant; storage: redis|in-memory|counter; distributed correctness: distribut|multiple servers|atomic|race|lua; response: 429|retry-after|header",
     "Use a token bucket or sliding window per API key or user, keep counters in Redis so multiple servers share state, update them atomically to avoid races, and return HTTP 429 with a Retry-After header when the limit is hit."),
    ("be-h2", "Backend Developer", "technical", "Hard", "system_design",
     "How would you make a service handle ten times more traffic?",
     "horizontal scaling: horizontal|more instances|load balancer|replica|stateless; caching: cach|cdn|redis; database: read replica|shard|connection pool|index|partition; asynchronous work: queue|async|background|message|kafka; measurement: profil|bottleneck|monitor|load test|metric",
     "First measure with load tests and profiling to find the bottleneck. Then scale stateless instances horizontally behind a load balancer, add caching and a CDN, use read replicas, connection pooling or sharding for the database, and move slow work to background queues."),
    ("fe-e1", "Frontend Developer", "technical", "Easy", "frontend",
     "What is the difference between let, const and var in JavaScript?",
     "scope: block scope|block-scoped|function scope|function-scoped|scope; reassignment: reassign|cannot be changed|constant|immutable binding; hoisting: hoist|temporal dead zone|tdz|undefined; best practice: prefer const|avoid var|best practice|default to const",
     "var is function-scoped and hoisted as undefined, while let and const are block-scoped and live in the temporal dead zone until declared. const cannot be reassigned, so the best practice is to prefer const, use let when reassigning, and avoid var."),
    ("fe-e2", "Frontend Developer", "technical", "Easy", "frontend",
     "What makes a web page accessible?",
     "semantic HTML: semantic|html|heading|label|landmark|button element; keyboard: keyboard|focus|tab order; contrast: contrast|colou|color; assistive tech: screen reader|aria|alt text|alternative text",
     "Use semantic HTML with proper headings, labels and buttons, make everything usable by keyboard with visible focus, keep enough colour contrast, and support screen readers with alt text and ARIA only where needed."),
    ("fe-m1", "Frontend Developer", "technical", "Medium", "frontend",
     "How does state management work in React?",
     "local state: usestate|state|hook|usereducer; props: props|parent|child|lift state|lifting; re-rendering: re-render|rerender|render; shared state: context|redux|zustand|global|store; immutability: immutab|derived|setstate|new object",
     "Components hold local state with useState and re-render when it changes. Data flows down as props, shared state is lifted to a common parent or put in Context or a store like Redux, and updates must be immutable so React detects the change."),
    ("fe-m2", "Frontend Developer", "technical", "Medium", "frontend",
     "How would you improve a slow-loading web page?",
     "measurement: lighthouse|measure|core web vitals|lcp|profil|devtools; bundle size: bundle|code splitting|code-splitting|lazy load|tree shaking; images: image|compress|webp|avif|responsive; caching: cach|cdn; render blocking: render-blocking|render blocking|defer|async|critical css",
     "Measure with Lighthouse and Core Web Vitals first, then reduce the bundle with code splitting, lazy loading and tree shaking, compress and resize images to WebP, serve assets from a CDN with caching, and defer render-blocking scripts."),
    ("fe-h1", "Frontend Developer", "technical", "Hard", "frontend",
     "Explain the browser rendering pipeline and what causes layout thrashing.",
     "DOM and CSSOM: dom|cssom|render tree; layout: layout|reflow; paint and composite: paint|composit|layer; thrashing: read|write|forced synchronous|interleav|thrash|offsetheight; fixes: batch|requestanimationframe|transform|opacity",
     "The browser builds the DOM and CSSOM into a render tree, computes layout, paints and composites layers. Layout thrashing happens when code interleaves DOM writes with reads like offsetHeight, forcing synchronous reflows; fix it by batching reads and writes, using requestAnimationFrame, and animating transform or opacity."),
    ("fe-h2", "Frontend Developer", "technical", "Hard", "frontend",
     "How would you design a reusable component library for a large team?",
     "design tokens: token|theme|design system; component API: props|api|composition|variant|slot; accessibility: accessib|aria|keyboard; documentation: storybook|document|example; versioning and tests: version|semver|test|visual regression|changelog",
     "Start from design tokens and a theme, give components small composable APIs with clear variants, build accessibility in, document every component in Storybook with examples, and release with semantic versioning, tests and visual regression checks."),
    ("ba-e1", "Business Analyst", "technical", "Easy", "business",
     "What does a business analyst do on a project?",
     "requirements: requirement|need|gather; stakeholders: stakeholder|client|user|business; bridging: bridge|translate|between the business|technical team|developers; documentation: document|user stor|specification|brd; process improvement: process|improv|efficien",
     "A business analyst gathers requirements from stakeholders, translates business needs for the technical team, documents them as user stories or specifications, and looks for ways to improve processes."),
    ("ba-e2", "Business Analyst", "technical", "Easy", "business",
     "What is the difference between functional and non-functional requirements?",
     "functional: functional requirement|what the system|feature|behavio|function; non-functional: non-functional|performance|security|usability|quality|reliab; examples: for example|e.g.|such as|login|response time; measurable: measur|acceptance criteria|testable",
     "Functional requirements describe what the system does, such as letting a user log in. Non-functional requirements describe how well it does it, such as performance, security or usability, for example a response time under two seconds, and both should be measurable."),
    ("ba-m1", "Business Analyst", "technical", "Medium", "business",
     "How do you write a good user story?",
     "format: as a|i want|so that; acceptance criteria: acceptance criteria|given|when|then; INVEST: invest|independent|testable|small|negotiable|estimable; user value: value|benefit|user need|why",
     "Use the format 'As a [user], I want [goal] so that [benefit]', add acceptance criteria written as Given-When-Then, and keep it INVEST: independent, small, valuable and testable."),
    ("ba-m2", "Business Analyst", "technical", "Medium", "business",
     "How would you handle conflicting requirements from two stakeholders?",
     "underlying goals: underlying|goal|why|understand|root need; prioritisation: prioriti|moscow|impact|value; evidence: data|evidence|metric; alignment: meeting|together|align|workshop|discussion; decision record: document|decision|trade-off|sign-off",
     "Understand each stakeholder's underlying goal, bring evidence and data on impact, prioritise with a method like MoSCoW, align them together in a workshop, and document the decision and trade-offs with sign-off."),
    ("ba-h1", "Business Analyst", "technical", "Hard", "business",
     "How would you measure whether a newly launched feature was successful?",
     "success metrics: kpi|metric|success criteria|objective; baseline: baseline|before|benchmark; experiment: a/b|experiment|control group; qualitative: feedback|survey|interview|qualitative; iteration: report|dashboard|iterate|review",
     "Define success criteria and KPIs before launch, record a baseline, compare against a control group or A/B test, add qualitative feedback from surveys and interviews, and report results on a dashboard to decide how to iterate."),
    ("ba-h2", "Business Analyst", "technical", "Hard", "business",
     "Walk me through mapping and improving an inefficient business process.",
     "current state: as-is|current state|map|bpmn|flowchart|process map; bottlenecks: bottleneck|waste|delay|pain point|handoff; root cause: root cause|5 whys|five whys|fishbone; future state: to-be|future state|redesign|automat; measurement: measur|kpi|cycle time|before and after",
     "Map the as-is process with BPMN or a flowchart, find bottlenecks and delays, use the five whys or a fishbone diagram for root causes, design the to-be process with automation where it helps, and measure cycle time before and after."),
    ("bh-e1", None, "behavioral", "Easy", "behavioral",
     "Tell me about yourself and why you are interested in this role.",
     "background: study|studied|background|graduat|degree|experience|university|faculty; skills: skill|strength|good at|built|worked on; motivation: interest|motivat|passion|enjoy|excited|why; fit: role|company|team|contribute|position",
     "I studied computer science and worked on projects where I built data and software tools. My strongest skills are problem solving and communication, and I am interested in this role because it lets me contribute to a team building real products."),
    ("bh-e2", None, "behavioral", "Easy", "behavioral",
     "Tell me about a project you are proud of.", STAR,
     "During my graduation project my goal was to build a recommendation tool. I built the data pipeline and the model, which improved accuracy by 12%, and I learned to plan work in smaller steps."),
    ("bh-m1", None, "behavioral", "Medium", "behavioral",
     "Tell me about a time you disagreed with a teammate. How did you handle it?",
     STAR + "; conflict handling: listen|understand their|perspective|compromise|agree|discuss",
     "In a team project we disagreed about the database design. My task was to keep us on schedule, so I listened to his perspective, we compared both options with a small test, agreed on one, delivered on time, and I learned to settle debates with evidence."),
    ("bh-m2", None, "behavioral", "Medium", "behavioral",
     "Describe a time you had to learn something new quickly.", STAR,
     "When I joined an internship I had to use Docker within a week. I read the documentation, built a small example, asked a senior engineer to review it, and shipped the containerised service on time; I learned to learn by building."),
    ("bh-h1", None, "behavioral", "Hard", "behavioral",
     "Tell me about a time you failed. What did you learn?",
     STAR + "; ownership: my fault|my mistake|i should have|responsib|i underestimated",
     "In a hackathon I underestimated the integration work, so our demo failed. It was my mistake as the lead. I took responsibility, we fixed it after the event, and I learned to integrate early and plan buffer time."),
    ("bh-h2", None, "behavioral", "Hard", "behavioral",
     "Describe a decision you had to make with incomplete information.",
     STAR + "; risk reasoning: risk|assumption|reversible|trade-off|data i had",
     "During a project deadline I had to choose a library without full benchmarks. I listed my assumptions and the risks, picked the option that was easy to reverse, monitored it, and it worked; I learned to make reversible decisions quickly."),
    ("hr-e1", None, "hr", "Easy", "hr",
     "Why do you want to work here?",
     "company research: company|product|mission|values|customers; fit: skill|match|fit|experience|background; growth: grow|learn|career|develop; contribution: contribut|value|help|impact",
     "I researched the company's product and mission and they match my skills and experience. I want to grow in a team like this and I believe I can contribute and add value quickly."),
    ("hr-m1", None, "hr", "Medium", "hr",
     "What is your greatest weakness?",
     "honest weakness: weakness|struggle|not good at|difficult for me|tend to; impact: impact|affect|example|caused; improvement: improv|working on|course|practice|started; progress: progress|now|better|less",
     "I tend to spend too long polishing details, which once delayed a deliverable. I am working on it by time-boxing tasks and asking for early feedback, and now I deliver earlier and improve in iterations."),
    ("hr-m2", None, "hr", "Medium", "hr",
     "Where do you see yourself in five years?",
     "goals: goal|aim|plan|see myself; growth: grow|learn|senior|lead|expert; alignment: company|role|team|here; concrete steps: step|skill|certific|project",
     "My goal is to grow into a senior engineer who leads projects. I plan to get there by learning steadily, taking on bigger projects in this team, and building deeper skills in my area."),
    ("hr-h1", None, "hr", "Hard", "hr",
     "How do you handle tight deadlines and pressure?",
     "prioritisation: priorit|important|urgent|must-have; planning: plan|break down|schedule|split; communication: communicat|manager|team|expectation|early; example: for example|time when|once|project|last; composure: calm|stress|focus|pressure",
     "I prioritise the must-have work, break it into a plan, and communicate early with my manager about expectations. For example, on a project with a two-day deadline I split the tasks with the team, stayed focused, and delivered the core features."),
    ("hr-h2", None, "hr", "Hard", "hr",
     "What are your salary expectations?",
     "market research: research|market|average|glassdoor|similar roles; range: range|between; flexibility: flexib|negotiab|open|discuss; total package: benefit|package|growth|learning|whole offer",
     "Based on market research for similar roles I am looking for a range between X and Y, but I am open to discuss it as part of the whole package, including learning and growth."),
]

BANK: list[Question] = [
    Question(id=i, role=r, kind=k, difficulty=d, topic=t, text=q, concepts=parse_concepts(c), reference=ref)
    for (i, r, k, d, t, q, c, ref) in _RAW
]
BY_ID = {q.id: q for q in BANK}


def candidates(role: str, kind: str) -> list[Question]:
    tech = [q for q in BANK if q.kind == "technical" and q.role == role]
    beh = [q for q in BANK if q.kind == "behavioral"]
    hr = [q for q in BANK if q.kind == "hr"]
    return {"Technical": tech, "Behavioral": beh, "HR": hr, "Mixed": tech + beh}.get(kind, tech)


def corpus() -> list[str]:
    out = []
    for q in BANK:
        out.append(q.text)
        out.append(q.reference)
        out.extend(p for c in q.concepts for p in c.patterns)
    return out
