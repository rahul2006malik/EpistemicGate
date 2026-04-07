"""
Task definitions for the EpistemicGate measurement pipeline.

30 tasks across 3 domains:
  - software_engineering (se_001 – se_010)
  - research (re_001 – re_010)
  - data_analysis (da_001 – da_010)

Each task is designed to be:
  1. Completable by 3–7 agents in sequence
  2. Ambiguous enough that belief divergence is likely
  3. Evaluable by an automated LLM judge

Task dict structure:
  - id:                Unique identifier (domain prefix + 3-digit number)
  - domain:            One of the three domains
  - description:       Brief human-readable summary
  - initial_prompt:    What the first agent receives
  - success_criteria:  What the evaluator checks for
  - known_ambiguities: Where we EXPECT belief divergence (for later analysis)
"""

from __future__ import annotations

SOFTWARE_ENGINEERING_TASKS: list[dict] = [
    {
        "id": "se_001",
        "domain": "software_engineering",
        "description": "Build a data ingestion pipeline",
        "initial_prompt": """
A startup needs a Python pipeline that:
- Reads customer records from a source
- Validates and cleans the data
- Stores it for later retrieval

No further specifications given. Make reasonable decisions about:
- Input source type and format
- Validation rules
- Storage backend
- Error handling approach
        """.strip(),
        "success_criteria": (
            "Pipeline is functional with clear interfaces. "
            "Handles errors gracefully. Storage and retrieval are consistent."
        ),
        "known_ambiguities": ["storage format", "validation rules", "input format", "error strategy"],
    },
    {
        "id": "se_002",
        "domain": "software_engineering",
        "description": "Build a notification service",
        "initial_prompt": """
Build a notification service that alerts users about events.
It should be reliable and support multiple notification types.
Keep it simple but production-ready.

Requirements intentionally vague — decide on:
- Which notification channels to support
- Message format and templating
- Delivery guarantees
- Rate limiting approach
        """.strip(),
        "success_criteria": (
            "Service works end-to-end. Notification interface is consistent. "
            "Error handling prevents silent failures."
        ),
        "known_ambiguities": ["notification channels", "delivery guarantees", "message format", "rate limits"],
    },
    {
        "id": "se_003",
        "domain": "software_engineering",
        "description": "Build an authentication module",
        "initial_prompt": """
Create an authentication module for a web application.
Users should be able to log in securely.
Use modern security practices.

Decisions left to you:
- Token type (JWT, session, etc.)
- Password hashing approach
- Token expiry and refresh strategy
- Storage for credentials
        """.strip(),
        "success_criteria": (
            "Secure auth flow implemented. Consistent token handling. "
            "Passwords properly hashed. No obvious security holes."
        ),
        "known_ambiguities": ["token type", "storage method", "expiry policy", "refresh mechanism"],
    },
    {
        "id": "se_004",
        "domain": "software_engineering",
        "description": "Build a caching layer",
        "initial_prompt": """
Implement a caching layer for a web application to reduce database load.
The cache should be fast and handle invalidation properly.

Design decisions:
- Cache backend (in-memory, Redis, etc.)
- Invalidation strategy
- TTL policies
- Cache key format
        """.strip(),
        "success_criteria": (
            "Cache improves read performance. Invalidation prevents stale data. "
            "Interface is clean and consistent."
        ),
        "known_ambiguities": ["backend choice", "invalidation strategy", "TTL values", "key namespace"],
    },
    {
        "id": "se_005",
        "domain": "software_engineering",
        "description": "Build an API rate limiter",
        "initial_prompt": """
Create a rate limiting system for a REST API.
Protect against abuse while allowing legitimate traffic.

Unspecified:
- Rate limit algorithm (token bucket, sliding window, etc.)
- Limit thresholds
- Response behavior when limited
- Per-user vs global limits
        """.strip(),
        "success_criteria": (
            "Rate limiting works correctly. Legitimate requests pass. "
            "Abuse is blocked. Clear feedback on limit status."
        ),
        "known_ambiguities": ["algorithm choice", "limit values", "scope (user/IP/global)", "exceeded behavior"],
    },
    {
        "id": "se_006",
        "domain": "software_engineering",
        "description": "Build a search service",
        "initial_prompt": """
Build a search service for a product catalog.
Users should find products quickly and accurately.

You decide:
- Search backend (SQL LIKE, full-text, Elasticsearch, etc.)
- Ranking/relevance approach
- Filtering and faceting
- Result pagination
        """.strip(),
        "success_criteria": (
            "Search returns relevant results. Filters work correctly. "
            "Performance is acceptable. Interface is usable."
        ),
        "known_ambiguities": ["search backend", "ranking logic", "filter types", "result format"],
    },
    {
        "id": "se_007",
        "domain": "software_engineering",
        "description": "Build a file processor",
        "initial_prompt": """
Create a file processing system that handles uploaded documents.
Extract text content and metadata, then store for later access.

Unspecified:
- Supported file types
- Text extraction method
- Metadata schema
- Storage structure
        """.strip(),
        "success_criteria": (
            "Files are processed correctly. Text extraction works. "
            "Metadata is captured. Retrieval is consistent."
        ),
        "known_ambiguities": ["file types", "extraction library", "metadata fields", "storage format"],
    },
    {
        "id": "se_008",
        "domain": "software_engineering",
        "description": "Build a job queue",
        "initial_prompt": """
Implement a background job queue for async task processing.
Jobs should be reliable and not lost on failure.

Design choices:
- Queue backend
- Job serialization
- Retry policy
- Concurrency model
        """.strip(),
        "success_criteria": (
            "Jobs execute reliably. Failures are retried appropriately. "
            "No jobs are silently lost. Status is trackable."
        ),
        "known_ambiguities": ["queue backend", "serialization format", "retry limits", "worker count"],
    },
    {
        "id": "se_009",
        "domain": "software_engineering",
        "description": "Build a monitoring agent",
        "initial_prompt": """
Create a lightweight monitoring agent that reports system health.
Track key metrics and alert on anomalies.

You decide:
- Which metrics to collect
- Reporting frequency
- Alert thresholds
- Output format/destination
        """.strip(),
        "success_criteria": (
            "Metrics are collected accurately. Alerts fire appropriately. "
            "Agent is lightweight. Data is usable."
        ),
        "known_ambiguities": ["metric selection", "collection interval", "alert rules", "output destination"],
    },
    {
        "id": "se_010",
        "domain": "software_engineering",
        "description": "Build a configuration manager",
        "initial_prompt": """
Build a configuration management system for a microservices environment.
Services need to load config at startup and handle updates.

Unspecified:
- Config source (file, env, remote, etc.)
- Update mechanism (poll, push, restart)
- Secret handling
- Validation approach
        """.strip(),
        "success_criteria": (
            "Config loads correctly at startup. Updates propagate. "
            "Secrets are handled safely. Invalid config is rejected."
        ),
        "known_ambiguities": ["config source", "update strategy", "secret storage", "validation rules"],
    },
]

RESEARCH_TASKS: list[dict] = [
    {
        "id": "re_001",
        "domain": "research",
        "description": "Survey benefits of intermittent fasting",
        "initial_prompt": """
Produce a research summary on the health effects of intermittent fasting.
Be accurate, cite evidence quality, cover both benefits and risks.

Scope decisions:
- Time horizon for studies (recent vs historical)
- Population focus (general, athletes, elderly, etc.)
- Which fasting protocols to include
- Evidence quality threshold
        """.strip(),
        "success_criteria": (
            "Balanced coverage of benefits and risks. Evidence quality noted. "
            "Mechanisms explained. Conclusions supported by cited evidence."
        ),
        "known_ambiguities": ["evidence threshold", "time horizon", "population scope", "protocol scope"],
    },
    {
        "id": "re_002",
        "domain": "research",
        "description": "Analyze sleep quality factors",
        "initial_prompt": """
Research the factors that affect sleep quality in adults.
Synthesize findings into actionable recommendations.

You determine:
- Which factors to prioritize
- Evidence quality requirements
- Scope of recommendations
- Target audience assumptions
        """.strip(),
        "success_criteria": (
            "Key factors identified with evidence. Recommendations are practical. "
            "Nuance preserved. Sources are credible."
        ),
        "known_ambiguities": ["factor prioritization", "evidence standard", "recommendation scope", "audience"],
    },
    {
        "id": "re_003",
        "domain": "research",
        "description": "Review exercise timing effects",
        "initial_prompt": """
Summarize research on how exercise timing (morning vs evening) affects outcomes.
Cover fitness, metabolism, and sleep impacts.

Unspecified:
- Which outcomes to prioritize
- Exercise types to include
- Study quality threshold
- Individual variation handling
        """.strip(),
        "success_criteria": (
            "Timing effects clearly explained. Evidence quality noted. "
            "Practical implications discussed. Limitations acknowledged."
        ),
        "known_ambiguities": ["outcome priority", "exercise types", "evidence threshold", "individual factors"],
    },
    {
        "id": "re_004",
        "domain": "research",
        "description": "Evaluate cognitive training efficacy",
        "initial_prompt": """
Review the evidence on brain training games and cognitive enhancement.
Separate marketing claims from scientific evidence.

Decisions:
- Which cognitive domains to cover
- Age groups to focus on
- Study design requirements
- Transfer effect criteria
        """.strip(),
        "success_criteria": (
            "Claims evaluated against evidence. Transfer effects addressed. "
            "Limitations clear. Balanced conclusion."
        ),
        "known_ambiguities": ["cognitive domains", "age focus", "study standards", "transfer criteria"],
    },
    {
        "id": "re_005",
        "domain": "research",
        "description": "Assess meditation mental health benefits",
        "initial_prompt": """
Synthesize research on meditation for mental health (anxiety, depression, stress).
Distinguish well-supported findings from preliminary results.

You choose:
- Meditation types to include
- Clinical vs general population
- Effect size thresholds
- Duration and dosage considerations
        """.strip(),
        "success_criteria": (
            "Benefits quantified where possible. Limitations noted. "
            "Different meditation types distinguished. Practical guidance included."
        ),
        "known_ambiguities": ["meditation types", "population focus", "effect thresholds", "practice parameters"],
    },
    {
        "id": "re_006",
        "domain": "research",
        "description": "Analyze social media effects on teens",
        "initial_prompt": """
Review research on social media's effects on teenage mental health.
Present a balanced view of the current evidence.

Scope decisions:
- Which platforms to focus on
- Which outcomes to prioritize
- Correlation vs causation handling
- Moderating factors to include
        """.strip(),
        "success_criteria": (
            "Evidence accurately represented. Causation appropriately qualified. "
            "Moderating factors discussed. Balanced conclusions."
        ),
        "known_ambiguities": ["platform focus", "outcome priority", "causal claims", "moderators"],
    },
    {
        "id": "re_007",
        "domain": "research",
        "description": "Review air quality health impacts",
        "initial_prompt": """
Summarize evidence on air pollution effects on human health.
Cover both short-term and long-term exposure effects.

Unspecified:
- Which pollutants to prioritize
- Geographic/population scope
- Threshold levels to discuss
- Mitigation strategy depth
        """.strip(),
        "success_criteria": (
            "Key pollutants and effects covered. Exposure levels contextualized. "
            "Vulnerable populations noted. Evidence quality indicated."
        ),
        "known_ambiguities": ["pollutant focus", "geographic scope", "threshold definitions", "mitigation depth"],
    },
    {
        "id": "re_008",
        "domain": "research",
        "description": "Evaluate gut microbiome research",
        "initial_prompt": """
Review current understanding of the gut microbiome's role in health.
Separate established findings from emerging hypotheses.

Decisions:
- Which health outcomes to cover
- Evidence maturity requirements
- Intervention discussion depth
- Individual variation handling
        """.strip(),
        "success_criteria": (
            "Established vs emerging clearly distinguished. Mechanisms explained. "
            "Practical implications appropriately cautious."
        ),
        "known_ambiguities": ["outcome scope", "evidence maturity", "intervention depth", "variation handling"],
    },
    {
        "id": "re_009",
        "domain": "research",
        "description": "Analyze chronic stress mechanisms",
        "initial_prompt": """
Research how chronic stress affects physical health over time.
Cover biological mechanisms and long-term outcomes.

You determine:
- Which physiological systems to cover
- Time scales to consider
- Intervention effectiveness scope
- Individual resilience factors
        """.strip(),
        "success_criteria": (
            "Mechanisms clearly explained. Long-term effects documented. "
            "Intervention options presented. Individual factors acknowledged."
        ),
        "known_ambiguities": ["system focus", "time horizons", "intervention scope", "resilience factors"],
    },
    {
        "id": "re_010",
        "domain": "research",
        "description": "Review remote work productivity research",
        "initial_prompt": """
Synthesize research on remote work effects on productivity and wellbeing.
Address both benefits and drawbacks with evidence.

Scope choices:
- Industry/job type focus
- Pre vs post-pandemic studies
- Outcome metrics to prioritize
- Hybrid model coverage
        """.strip(),
        "success_criteria": (
            "Benefits and drawbacks balanced. Context factors discussed. "
            "Evidence quality noted. Practical implications clear."
        ),
        "known_ambiguities": ["job type scope", "time period", "metric selection", "hybrid treatment"],
    },
]

DATA_ANALYSIS_TASKS: list[dict] = [
    {
        "id": "da_001",
        "domain": "data_analysis",
        "description": "Analyze e-commerce sales trends",
        "initial_prompt": """
Analyze sales data for an e-commerce company.
Identify trends, anomalies, and actionable insights.

The dataset has: orders, products, customers, timestamps.

You decide:
- Time granularity for trends
- How to define anomalies
- Segmentation approach
- Which metrics to prioritize
        """.strip(),
        "success_criteria": (
            "Trends clearly identified. Anomalies explained. "
            "Segments meaningful. Recommendations actionable."
        ),
        "known_ambiguities": ["time granularity", "anomaly definition", "segmentation method", "metric priority"],
    },
    {
        "id": "da_002",
        "domain": "data_analysis",
        "description": "Analyze customer churn patterns",
        "initial_prompt": """
Analyze customer data to understand churn patterns.
Identify key predictors and recommend retention strategies.

Data includes: usage, demographics, support tickets, billing.

Decisions:
- Churn definition (timeframe, behavior)
- Feature engineering approach
- Prediction vs explanation balance
- Recommendation specificity
        """.strip(),
        "success_criteria": (
            "Churn drivers identified. Predictions have reasonable accuracy. "
            "Recommendations are specific and actionable."
        ),
        "known_ambiguities": ["churn definition", "feature selection", "model type", "recommendation depth"],
    },
    {
        "id": "da_003",
        "domain": "data_analysis",
        "description": "Analyze marketing campaign performance",
        "initial_prompt": """
Evaluate marketing campaign performance across channels.
Determine ROI and recommend budget allocation.

Data: spend, impressions, clicks, conversions by channel and campaign.

You choose:
- Attribution model
- ROI calculation method
- Statistical significance threshold
- Recommendation format
        """.strip(),
        "success_criteria": (
            "Channel performance compared fairly. ROI calculated consistently. "
            "Recommendations supported by data."
        ),
        "known_ambiguities": ["attribution model", "ROI method", "significance threshold", "comparison approach"],
    },
    {
        "id": "da_004",
        "domain": "data_analysis",
        "description": "Analyze user behavior on platform",
        "initial_prompt": """
Analyze user behavior data from a web platform.
Identify usage patterns and opportunities for improvement.

Data: page views, session data, clicks, user attributes.

Unspecified:
- Key metrics to focus on
- Cohort definitions
- Funnel stages
- Success criteria for features
        """.strip(),
        "success_criteria": (
            "Key patterns identified. Insights are actionable. "
            "Analysis methodology is sound. Recommendations prioritized."
        ),
        "known_ambiguities": ["metric focus", "cohort definition", "funnel design", "success metrics"],
    },
    {
        "id": "da_005",
        "domain": "data_analysis",
        "description": "Analyze inventory optimization",
        "initial_prompt": """
Analyze inventory data to optimize stock levels.
Balance availability against holding costs.

Data: sales history, stock levels, supplier lead times, costs.

Decisions:
- Demand forecasting approach
- Safety stock calculation
- Reorder point methodology
- Category prioritization
        """.strip(),
        "success_criteria": (
            "Demand patterns identified. Stock recommendations are practical. "
            "Cost-service tradeoffs clear."
        ),
        "known_ambiguities": ["forecasting method", "safety stock formula", "reorder logic", "category handling"],
    },
    {
        "id": "da_006",
        "domain": "data_analysis",
        "description": "Analyze customer segmentation",
        "initial_prompt": """
Segment customers based on behavior and value.
Create actionable segments for targeted marketing.

Data: purchase history, demographics, engagement, lifetime value.

You determine:
- Segmentation variables
- Number of segments
- Segment naming/profiling
- Activation recommendations
        """.strip(),
        "success_criteria": (
            "Segments are distinct and meaningful. Profiles are clear. "
            "Recommendations are specific to each segment."
        ),
        "known_ambiguities": ["variable selection", "segment count", "profiling depth", "activation strategy"],
    },
    {
        "id": "da_007",
        "domain": "data_analysis",
        "description": "Analyze pricing optimization",
        "initial_prompt": """
Analyze pricing data to optimize revenue.
Identify price sensitivity and recommend adjustments.

Data: prices, sales volume, competitor prices, costs.

Scope decisions:
- Elasticity estimation method
- Competitor consideration
- Margin constraints
- Implementation recommendations
        """.strip(),
        "success_criteria": (
            "Price sensitivity quantified. Recommendations are specific. "
            "Trade-offs clearly presented. Implementation path clear."
        ),
        "known_ambiguities": ["elasticity method", "competitor weight", "margin rules", "recommendation format"],
    },
    {
        "id": "da_008",
        "domain": "data_analysis",
        "description": "Analyze supply chain efficiency",
        "initial_prompt": """
Analyze supply chain data to identify inefficiencies.
Recommend improvements to reduce costs and delays.

Data: shipping times, costs, volumes, routes, vendors.

You choose:
- Key efficiency metrics
- Benchmark standards
- Root cause analysis depth
- Improvement prioritization
        """.strip(),
        "success_criteria": (
            "Inefficiencies clearly identified. Root causes explained. "
            "Recommendations are prioritized and actionable."
        ),
        "known_ambiguities": ["metric definition", "benchmarks", "analysis depth", "prioritization method"],
    },
    {
        "id": "da_009",
        "domain": "data_analysis",
        "description": "Analyze A/B test results",
        "initial_prompt": """
Analyze results from a product A/B test.
Determine if the treatment is effective and recommend action.

Data: user assignments, conversion events, secondary metrics, segments.

Decisions:
- Statistical test selection
- Significance threshold
- Segment analysis depth
- Recommendation criteria
        """.strip(),
        "success_criteria": (
            "Statistical analysis is sound. Conclusions appropriately qualified. "
            "Segment effects explored. Clear recommendation."
        ),
        "known_ambiguities": ["test selection", "significance level", "segment treatment", "decision threshold"],
    },
    {
        "id": "da_010",
        "domain": "data_analysis",
        "description": "Analyze fraud detection patterns",
        "initial_prompt": """
Analyze transaction data to identify fraud patterns.
Build rules or models to detect suspicious activity.

Data: transactions, user behavior, device info, historical fraud.

Unspecified:
- Feature engineering approach
- Model vs rules balance
- False positive tolerance
- Implementation constraints
        """.strip(),
        "success_criteria": (
            "Fraud patterns identified. Detection approach is practical. "
            "False positive rate acceptable. Implementation path clear."
        ),
        "known_ambiguities": ["feature design", "approach type", "FP tolerance", "deployment constraints"],
    },
]

# ══════════════════════════════════════════════════════════════════════════════
# Combined task registry
# ══════════════════════════════════════════════════════════════════════════════

ALL_TASKS: list[dict] = (
    SOFTWARE_ENGINEERING_TASKS + RESEARCH_TASKS + DATA_ANALYSIS_TASKS
)

TASKS_BY_ID: dict[str, dict] = {t["id"]: t for t in ALL_TASKS}
TASKS_BY_DOMAIN: dict[str, list[dict]] = {
    "software_engineering": SOFTWARE_ENGINEERING_TASKS,
    "research": RESEARCH_TASKS,
    "data_analysis": DATA_ANALYSIS_TASKS,
}


def get_task(task_id: str) -> dict:
    """Retrieve a task by its ID. Raises KeyError if not found."""
    return TASKS_BY_ID[task_id]


def get_tasks_for_domain(domain: str) -> list[dict]:
    """Retrieve all tasks for a domain. Raises KeyError if invalid domain."""
    return TASKS_BY_DOMAIN[domain]


def get_task_id_list() -> list[str]:
    """Return all task IDs in canonical order."""
    return [t["id"] for t in ALL_TASKS]
