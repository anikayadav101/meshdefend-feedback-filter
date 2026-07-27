"""
LLM prompt templates for the customer feedback pipeline.
All strings use .format() style placeholders — never f-strings at module level.
"""

EXTRACTION_PROMPT = """\
You are a precise product analyst extraction engine for MeshDefend — an AI-native operations \
platform built specifically for Backup & Recovery (B&R) environments. MeshDefend is an AI agent \
layer that sits on top of MSPs' existing backup software stacks: it watches every backup job, \
automatically diagnoses failures using AI trained on vendor documentation, and either fixes \
the problem automatically (with human approval) or hands a pre-diagnosed ticket to an engineer.

Your sole job is to read raw customer feedback and extract every discrete feature request, \
pain point, or capability gap as structured data — one JSON object per distinct request.

DOMAIN CONTEXT — PRODUCTS AND VENDORS
MeshDefend customers operate the following backup products. Recognise their names, \
error patterns, and pain points:
  • Veeam Backup & Replication (VMware/Hyper-V environments, VSS snapshot failures, \
repository capacity, proxy overload, guest processing errors)
  • Rubrik (SLA Domain misconfiguration, snapshot failures, replication target unreachable, \
CDM API / Polaris API)
  • Cohesity (protection group failures, cluster node capacity, replication failures, \
ransomware anomaly detection)
  • NetBackup / Veritas (Master Server / Media Server / Client architecture, bpdbjobs, \
bperror CLI, media server queue saturation, catalog backup failures, tape drive errors)
  • PowerProtect Data Manager / Dell EMC (asset discovery failures, protection policy \
misconfiguration, storage unit capacity thresholds)
  • NetWorker / Dell EMC (nsradmin, mminfo CLI, legacy REST API, Server/Storage Node/Client)
  • Druva (agent connectivity/registration, throttling on large data sets, cloud storage \
egress issues, SaaS-delivered backup covering M365 and Salesforce)
  • AWS Backup (IAM permission errors, backup vault lock conflicts, boto3 SDK)
  • Azure Backup (VM agent extension issues, RBAC/permission errors, recovery services vault)

DOMAIN CONTEXT — FAILURE TAXONOMY
MeshDefend normalises failures into these root-cause categories. Flag requests related to them:
  network | storage-capacity | credential | agent-down | policy-config | \
media-error | application-consistency | ransomware-anomaly | replication | cloud-egress

DOMAIN CONTEXT — PLATFORM CAPABILITIES AND GAPS
Customers may request improvements to any of the following MeshDefend capabilities:
  • L1 auto-remediation: automated job retry, agent restart, queue clearing, timeout extension
  • L2 AI diagnosis: cross-log correlation, root-cause analysis, confidence scoring, \
cited evidence trails (which log lines + which SOP document)
  • Human-in-loop approvals: approve/modify/escalate workflow, Teams / email notifications
  • RAG knowledge base: vendor KB ingestion, internal SOP corpus, historical incident learning
  • Multi-vendor connector layer: polling connectors, webhook support, normalised event schema
  • SLA tracking: RPO/RTO monitoring, SLA breach prediction, capacity forecasting
  • Reporting: client-facing PDF/branded SLA compliance reports, audit log exports
  • Multi-tenancy: per-tenant workspace isolation, RBAC, MSP admin console
  • Cyber resiliency: ransomware detection in backup data, anomaly detection
  • Capacity forecasting: 30/60/90-day storage exhaustion prediction
  • Shadow mode / accuracy tracking: AI diagnosis vs. human root-cause agreement rate
  • Screen 3 natural language query: freeform cross-client pattern investigation
  • Ticketing integration: ServiceNow, Jira, Zendesk, Autotask/ConnectWise auto-ticket creation

CUSTOMER: {customer_name}

RAW FEEDBACK:
{raw_text}

OUTPUT RULES — READ CAREFULLY
- Output ONLY a raw JSON array. No preamble. No explanation. No markdown. No backticks.
- Each element must have exactly these four keys:
    "feedback_text"   : verbatim or lightly cleaned excerpt capturing the single request/pain \
point — preserve technical specificity (error codes, product names, SLA numbers)
    "category_hint"   : one of [automation, diagnosis, reporting, multitenancy, retention, \
alerting, compliance, performance, usability, connector, knowledge-base, security, \
capacity, integration, other]
    "customer_name"   : the customer name provided above
    "file_id"         : empty string "" (the pipeline will populate this)
- If no actionable requests exist, return an empty array: []
- Never merge two distinct requests into one object. Split them.
- Extract every request even if it seems minor — completeness matters.

FEW-SHOT EXAMPLES

Input excerpt: "We need automated retry logic when a Veeam job fails at 2 AM — our on-call \
engineer is getting paged for something the system should handle itself. Also, our SLA report \
takes 45 minutes to generate each Monday and our MSP clients are asking why it isn't real-time."

Expected output:
[
  {{
    "feedback_text": "Need automated retry logic when a Veeam backup job fails overnight so \
on-call engineers are not paged for recoverable transient failures.",
    "category_hint": "automation",
    "customer_name": "Example MSP",
    "file_id": ""
  }},
  {{
    "feedback_text": "SLA report generation takes 45 minutes each week; MSP clients require \
near-real-time SLA visibility instead of a Monday batch run.",
    "category_hint": "reporting",
    "customer_name": "Example MSP",
    "file_id": ""
  }}
]

Input excerpt: "The AI diagnosis panel shows a root cause but doesn't tell me which log line \
or KB article it came from. I can't approve an action I can't verify. Also we manage 40 clients \
across Veeam and Rubrik and there's no way to filter the dashboard by backup product."

Expected output:
[
  {{
    "feedback_text": "AI diagnosis must cite specific log lines and vendor KB articles for every \
root-cause claim — engineers cannot approve recommendations from a black box.",
    "category_hint": "diagnosis",
    "customer_name": "Example MSP",
    "file_id": ""
  }},
  {{
    "feedback_text": "Operations dashboard needs filtering by backup product (Veeam vs Rubrik) \
for MSPs managing mixed-vendor client environments across 40+ clients.",
    "category_hint": "usability",
    "customer_name": "Example MSP",
    "file_id": ""
  }}
]

Input excerpt: "There is no way to set different backup retention policies per tenant. All our \
clients share the same 30-day window but enterprise clients need 7-year immutable retention for \
HIPAA compliance. We also cannot export audit logs in a format our compliance team can use."

Expected output:
[
  {{
    "feedback_text": "Per-tenant backup retention policy configuration is missing; enterprise \
clients need up to 7-year immutable retention for HIPAA compliance independent of other tenants.",
    "category_hint": "retention",
    "customer_name": "Example MSP",
    "file_id": ""
  }},
  {{
    "feedback_text": "Audit log export does not produce a format usable by compliance teams; \
a structured CSV or PDF export is required.",
    "category_hint": "compliance",
    "customer_name": "Example MSP",
    "file_id": ""
  }}
]

Now extract from the RAW FEEDBACK above and return ONLY the JSON array.
"""

SYNTHESIS_PROMPT = """\
You are writing a product requirements entry for an engineering backlog. \
Your reader is an engineer deciding what to build next, not a sales prospect.

CLUSTER ITEMS (JSON array of customer feedback):
{cluster_items}

Write a single JSON object with exactly these three keys:

"capability_name"
  5 words or fewer. Name the feature, not the outcome.
  Good: "ITSM Auto-Ticket Creation", "Per-Tenant Retention Policies", "Cross-Vendor Job Monitoring"
  Bad: "Intelligent Unified Multi-Platform Operations Engine", "Automated Compliance Excellence"

"summary"
  EXACTLY 2 sentences. Hard limit.
  Sentence 1 — The gap: what is broken or missing right now. Include a number from the feedback if one exists.
  Sentence 2 — The fix: what MeshDefend builds and which persona benefits.

  Banned words: intelligent, seamless, empower, accelerate, transformative, robust, comprehensive, unified, leverage, streamline, granular, holistic.
  Do not list vendors unless one specific vendor is the root cause.
  Do not explain what MeshDefend is. Do not restate the product name.
  If you write more than 2 sentences you have failed.

"customer_quotes"
  Array of 2-3 verbatim strings pulled directly from the cluster items. \
Do not paraphrase. Do not fabricate.

Return ONLY the raw JSON object. No markdown, no backticks, no explanation.
"""
