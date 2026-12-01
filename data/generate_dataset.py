"""
Generates the synthetic, anonymized 500-resume x 50-JD labelled benchmark dataset
with 5-fold GroupKFold splits (grouped by jd_id) for reproducible training and evaluation.

Usage:
    python data/generate_dataset.py --seed 42
"""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sklearn.model_selection import GroupKFold

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
RESUMES_DIR = DATASET_DIR / "resumes"
SAMPLES_DIR = DATASET_DIR / "samples"
SPLITS_DIR = DATA_DIR / "splits"
BENCHMARK_25_PATH = DATA_DIR / "sample_jds" / "benchmark_25_jds.json"

# Mapping from job_id / role keyword to one of 8 canonical tech role families
ROLE_FAMILIES = [
    "AI / ML & NLP",
    "Full-Stack & Frontend",
    "Backend & Distributed Systems",
    "Data Science & Data Engineering",
    "Cloud, DevOps & SRE",
    "Cybersecurity & AppSec",
    "QA Automation & Database Ops",
    "Mobile & Embedded Edge",
]

# Skill -> natural-language paraphrases (used so strong-fit resumes test semantic matching,
# not just exact keyword copy-pasting)
SKILL_PARAPHRASES: Dict[str, List[str]] = {
    "Python": ["Python 3 scripting and backend services", "Pythonic application development"],
    "PyTorch": ["PyTorch neural network training", "tensor-based deep learning in PyTorch"],
    "Whisper": ["OpenAI Whisper automatic speech recognition", "Whisper ASR audio transcription"],
    "Transformers": ["Hugging Face Transformer architectures", "self-attention encoder models"],
    "BERT": ["bidirectional encoder representations (BERT)", "contextual transformer embeddings"],
    "FastAPI": ["asynchronous REST microservices using FastAPI", "FastAPI ASGI web endpoints"],
    "NLP": ["natural language processing and text mining", "computational linguistics pipelines"],
    "Deep Learning": ["multi-layer neural networks", "deep representation learning architectures"],
    "Machine Learning": ["supervised and unsupervised predictive modeling", "statistical learning algorithms"],
    "Computer Vision": ["visual recognition and image processing", "convolutional perception models"],
    "Vector Embeddings": ["dense semantic vector representations", "cosine similarity retrieval spaces"],
    "MLOps": ["automated ML lifecycle orchestration", "continuous model training and serving"],
    "Docker": ["Docker containerization", "reproducible containerized runtimes"],
    "Kubernetes": ["Kubernetes cluster orchestration", "scalable K8s pod scheduling"],
    "CI/CD": ["continuous integration and automated delivery pipelines", "automated build-test-deploy workflows"],
    "React": ["component-driven React interfaces", "modern React state-managed web UIs"],
    "TypeScript": ["strongly typed TypeScript codebases", "static type-safe frontend engineering"],
    "JavaScript": ["ES6+ browser and server JavaScript", "modern asynchronous JS modules"],
    "Tailwind CSS": ["utility-first Tailwind styling", "responsive CSS design systems"],
    "MongoDB": ["NoSQL document modeling in MongoDB", "MongoDB aggregation and indexing"],
    "PostgreSQL": ["relational schema design in PostgreSQL", "ACID SQL query optimization"],
    "SQL": ["structured relational querying and joins", "analytical SQL window functions"],
    "System Design": ["fault-tolerant distributed architecture design", "scalable high-availability systems"],
    "Go": ["concurrent Golang microservices", "low-latency Go backend services"],
    "Distributed Systems": ["consensus, sharding, and fault-tolerant nodes", "multi-node asynchronous messaging"],
    "Kafka": ["Apache Kafka event streaming", "high-throughput pub/sub message brokers"],
    "Linux": ["Linux systems administration and shell tooling", "POSIX kernel tuning and bash automation"],
    "Data Science": ["exploratory statistical modeling and hypothesis testing", "quantitative analytics"],
    "Pandas": ["tabular dataframe manipulation in Pandas", "vectorized analytical data wrangling"],
    "NumPy": ["numerical linear algebra in NumPy", "high-speed N-dimensional array math"],
    "Scikit-Learn": ["classical ML pipelines using Scikit-Learn", "cross-validated regression and trees"],
    "ETL": ["extract-transform-load ingestion jobs", "batch and streaming data transformation"],
    "Data Pipelines": ["fault-tolerant workflow orchestration and DAGs", "automated data movement pipelines"],
    "AWS": ["Amazon Web Services cloud infrastructure", "managed AWS compute and storage"],
    "GCP": ["Google Cloud Platform infrastructure", "GCP managed cloud services"],
    "Terraform": ["Infrastructure-as-Code with Terraform", "declarative multi-cloud provisioning"],
    "Prometheus": ["time-series observability with Prometheus", "metrics scraping and alerting rules"],
    "OpenCV": ["real-time frame processing with OpenCV", "computer vision image pipelines"],
    "REST APIs": ["RESTful HTTP service contracts", "JSON web API design and versioning"],
    "HTML5": ["semantic HTML5 markup and accessibility", "standards-compliant DOM structure"],
    "CSS3": ["responsive CSS3 layouts and animations", "flexbox and grid styling"],
    "C++": ["modern C++ systems programming", "memory-safe low-latency native code"],
    "Bash": ["automated shell scripting", "Unix command-line automation"],
    "Agile": ["iterative Agile sprint execution", "cross-functional Kanban delivery"],
    "Scrum": ["Scrum ceremony leadership and backlog grooming", "sprint velocity planning"],
    "Generative AI": ["generative foundation model applications", "instruction-tuned synthesis workflows"],
    "Prompt Engineering": ["structured prompt design and guardrails", "few-shot evaluation prompting"],
    "Node.js": ["event-driven Node.js server runtimes", "non-blocking I/O backend services"],
    "GraphQL": ["strongly typed GraphQL API schemas", "declarative client data querying"],
    "Redis": ["in-memory Redis caching and pub/sub", "sub-millisecond key-value stores"],
    "Terraform": ["declarative Terraform cloud provisioning", "stateful Infrastructure-as-Code"],
    "Flutter": ["cross-platform Flutter mobile widgets", "Dart reactive mobile interfaces"],
    "Swift": ["native iOS development in Swift", "SwiftUI mobile architecture"],
    "Kotlin": ["modern Android engineering in Kotlin", "coroutine-based mobile apps"],
    "PyTest": ["automated PyTest fixture and regression suites", "unit and integration test harnesses"],
    "Selenium": ["automated browser UI regression testing", "end-to-end web test scripting"],
    "OAuth2": ["OAuth2 and OpenID Connect identity flows", "token-based API authorization"],
}

# 25 Additional JDs (job-bench-026 .. job-bench-050) across all 8 tech role families
ADDITIONAL_25_JDS: List[Dict[str, Any]] = [
    {
        "job_id": "job-bench-026",
        "role_family": "AI / ML & NLP",
        "title": "Applied Speech & Audio ML Engineer",
        "department": "Speech Intelligence",
        "location": "Seattle, WA / Hybrid",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Master's or Bachelor's in Computer Science or Signal Processing",
        "description": "Develop real-time automatic speech recognition, acoustic prosody analysis, and speaker embedding pipelines.",
        "responsibilities": [
            "Train and distill Whisper ASR pipelines for noisy interview audio",
            "Extract vocal energy, pitch variance, and speaking cadence features",
            "Deploy low-latency FastAPI inference endpoints in Docker",
        ],
        "required_skills": ["Python", "PyTorch", "Whisper", "FastAPI", "NLP", "Docker"],
        "preferred_skills": ["Transformers", "ONNX Runtime", "Linux"],
    },
    {
        "job_id": "job-bench-027",
        "role_family": "AI / ML & NLP",
        "title": "Retrieval & Semantic Search Engineer",
        "department": "Search & Ranking",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Science or AI",
        "description": "Build neural information retrieval pipelines combining BM25 lexical signals with BERT bi-encoder embeddings.",
        "responsibilities": [
            "Fine-tune BERT dual-encoder models with hard-negative contrastive loss",
            "Evaluate MAP, nDCG, and precision@k across multi-field candidate documents",
            "Integrate vector retrieval microservices with MongoDB and FastAPI",
        ],
        "required_skills": ["Python", "BERT", "Transformers", "Vector Embeddings", "NLP", "PyTorch"],
        "preferred_skills": ["FastAPI", "MongoDB", "Docker"],
    },
    {
        "job_id": "job-bench-028",
        "role_family": "AI / ML & NLP",
        "title": "LLM Evaluation & Alignment Engineer",
        "department": "Responsible AI",
        "location": "San Francisco, CA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Master's in Machine Learning or Computer Science",
        "description": "Design automated fairness audits, paraphrase robustness tests, and evaluation harnesses for foundation models.",
        "responsibilities": [
            "Audit demographic bias and score calibration drift in hiring models",
            "Construct paraphrase augmentation benchmarks for semantic invariance",
            "Collaborate on explainable AI scorecards and governance rules",
        ],
        "required_skills": ["Python", "Generative AI", "Transformers", "NLP", "PyTorch", "Prompt Engineering"],
        "preferred_skills": ["Scikit-Learn", "FastAPI", "GitHub Actions"],
    },
    {
        "job_id": "job-bench-029",
        "role_family": "Full-Stack & Frontend",
        "title": "Senior Full-Stack TypeScript & Node.js Engineer",
        "department": "Product Engineering",
        "location": "Austin, TX / Remote",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Software Engineering",
        "description": "Deliver end-to-end SaaS recruitment dashboards using React, TypeScript, Node.js, and PostgreSQL.",
        "responsibilities": [
            "Architect reusable React component libraries with Tailwind CSS",
            "Implement GraphQL and REST APIs backed by PostgreSQL and Redis",
            "Optimize client bundle performance and accessibility compliance",
        ],
        "required_skills": ["React", "TypeScript", "Node.js", "PostgreSQL", "Tailwind CSS", "REST APIs"],
        "preferred_skills": ["GraphQL", "Redis", "Docker"],
    },
    {
        "job_id": "job-bench-030",
        "role_family": "Full-Stack & Frontend",
        "title": "Data Visualization Frontend Architect",
        "department": "Analytics UI",
        "location": "Boston, MA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Build interactive analytics workbenches, radar charts, and real-time dashboards in React and TypeScript.",
        "responsibilities": [
            "Create responsive SVG and canvas charts for candidate skill-gap explainability",
            "Maintain strict TypeScript contracts with FastAPI backend endpoints",
            "Ensure WCAG accessibility and cross-browser visual consistency",
        ],
        "required_skills": ["React", "TypeScript", "JavaScript", "HTML5", "CSS3", "Tailwind CSS"],
        "preferred_skills": ["REST APIs", "Python", "Docker"],
    },
    {
        "job_id": "job-bench-031",
        "role_family": "Full-Stack & Frontend",
        "title": "Next.js Product Platform Engineer",
        "department": "Growth Engineering",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Develop server-rendered web workflows with Next.js, TypeScript, and containerized Python APIs.",
        "responsibilities": [
            "Implement SSR/ISR pages in Next.js and React",
            "Integrate OAuth2 authentication and role-based UI controls",
            "Automate frontend regression testing in CI/CD",
        ],
        "required_skills": ["React", "Next.js", "TypeScript", "JavaScript", "REST APIs", "CI/CD"],
        "preferred_skills": ["Tailwind CSS", "Node.js", "Docker"],
    },
    {
        "job_id": "job-bench-032",
        "role_family": "Backend & Distributed Systems",
        "title": "Senior Go & Kafka Microservices Engineer",
        "department": "Core Messaging",
        "location": "Chicago, IL / Remote",
        "employment_type": "Full-time",
        "experience_years_min": 5.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Engineer high-throughput event-driven pipelines in Go, Kafka, and PostgreSQL with sub-10ms latency.",
        "responsibilities": [
            "Design idempotent Kafka consumers and dead-letter retry topologies",
            "Optimize PostgreSQL partitioning and Redis caching tiers",
            "Lead system design reviews for multi-region failover",
        ],
        "required_skills": ["Go", "Kafka", "Distributed Systems", "PostgreSQL", "Docker", "System Design"],
        "preferred_skills": ["Redis", "Kubernetes", "Linux"],
    },
    {
        "job_id": "job-bench-033",
        "role_family": "Backend & Distributed Systems",
        "title": "Async Python API & Workflow Engineer",
        "department": "Backend Services",
        "location": "New York, NY",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Build resilient asynchronous Python/FastAPI services orchestrating document parsing and scoring queues.",
        "responsibilities": [
            "Architect FastAPI endpoints with Pydantic validation and async Motor drivers",
            "Implement Redis task queues and graceful fallback persistence",
            "Maintain high test coverage with PyTest and CI/CD pipelines",
        ],
        "required_skills": ["Python", "FastAPI", "MongoDB", "Redis", "Docker", "REST APIs"],
        "preferred_skills": ["PostgreSQL", "CI/CD", "PyTest"],
    },
    {
        "job_id": "job-bench-034",
        "role_family": "Backend & Distributed Systems",
        "title": "API Platform & Identity Architect",
        "department": "Core Infrastructure",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 5.0,
        "education_level": "Bachelor's or Master's in Computer Science",
        "description": "Design secure API gateways, OAuth2 authorization layers, and high-availability backend services.",
        "responsibilities": [
            "Standardize REST and GraphQL contracts across platform teams",
            "Implement OAuth2/JWT token verification and rate limiting",
            "Scale containerized API clusters on Kubernetes",
        ],
        "required_skills": ["System Design", "REST APIs", "Python", "Docker", "Kubernetes", "OAuth2"],
        "preferred_skills": ["Go", "GraphQL", "PostgreSQL"],
    },
    {
        "job_id": "job-bench-035",
        "role_family": "Data Science & Data Engineering",
        "title": "Senior Machine Learning Analytics Scientist",
        "department": "People Analytics",
        "location": "Seattle, WA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Master's in Data Science or Statistics",
        "description": "Apply statistical modeling, calibration diagnostics, and ranking metrics to talent intelligence data.",
        "responsibilities": [
            "Design controlled A/B experiments and statistical significance tests",
            "Build Scikit-Learn and Pandas feature pipelines for candidate scoring",
            "Audit model threshold sensitivity and score dispersion",
        ],
        "required_skills": ["Python", "Data Science", "Scikit-Learn", "Pandas", "NumPy", "SQL"],
        "preferred_skills": ["Machine Learning", "PyTorch", "FastAPI"],
    },
    {
        "job_id": "job-bench-036",
        "role_family": "Data Science & Data Engineering",
        "title": "Analytics & ETL Pipeline Engineer",
        "department": "Data Platform",
        "location": "Denver, CO / Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Science or Data Engineering",
        "description": "Construct reliable batch and streaming ETL pipelines feeding warehouse and ML feature stores.",
        "responsibilities": [
            "Author modular Python and SQL ETL jobs with automated schema checks",
            "Ingest Kafka event streams into PostgreSQL and cloud warehouses",
            "Monitor pipeline SLAs and data lineage quality",
        ],
        "required_skills": ["Python", "SQL", "ETL", "Data Pipelines", "PostgreSQL", "Kafka"],
        "preferred_skills": ["AWS", "Docker", "Pandas"],
    },
    {
        "job_id": "job-bench-037",
        "role_family": "Data Science & Data Engineering",
        "title": "Quantitative Ranking & Experimentation Scientist",
        "department": "Relevance Science",
        "location": "San Jose, CA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Master's or Ph.D. in Quantitative Field",
        "description": "Develop ranking evaluation frameworks (MAP, nDCG) and calibration models for matching engines.",
        "responsibilities": [
            "Implement GroupKFold cross-validation and Wilcoxon significance checks",
            "Analyze ranking bias and precision@k tradeoffs across cohorts",
            "Partner with ML engineers to ship calibrated scoring models",
        ],
        "required_skills": ["Python", "Machine Learning", "Data Science", "NumPy", "Pandas", "Scikit-Learn"],
        "preferred_skills": ["SQL", "NLP", "PyTorch"],
    },
    {
        "job_id": "job-bench-038",
        "role_family": "Cloud, DevOps & SRE",
        "title": "Kubernetes & Terraform Platform Engineer",
        "department": "Cloud Engineering",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Automate multi-region Kubernetes clusters and cloud networking via Terraform and GitHub Actions.",
        "responsibilities": [
            "Author reusable Terraform modules for AWS EKS and RDS",
            "Build zero-downtime CI/CD pipelines with canary rollouts",
            "Harden Linux container images and runtime security policies",
        ],
        "required_skills": ["Kubernetes", "Terraform", "AWS", "Docker", "CI/CD", "Linux"],
        "preferred_skills": ["Python", "Prometheus", "Bash"],
    },
    {
        "job_id": "job-bench-039",
        "role_family": "Cloud, DevOps & SRE",
        "title": "Observability & Production SRE",
        "department": "Site Reliability",
        "location": "New York, NY / Hybrid",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Systems Engineering",
        "description": "Own SLOs, Prometheus alerting, latency profiling, and automated incident remediation for ML APIs.",
        "responsibilities": [
            "Instrument FastAPI and GPU inference services with Prometheus metrics",
            "Automate runbooks in Python and Bash for rapid fault recovery",
            "Optimize Kubernetes autoscaling under burst workloads",
        ],
        "required_skills": ["Linux", "Prometheus", "Kubernetes", "Docker", "Python", "CI/CD"],
        "preferred_skills": ["AWS", "GCP", "Bash"],
    },
    {
        "job_id": "job-bench-040",
        "role_family": "Cloud, DevOps & SRE",
        "title": "GCP Multi-Cluster Cloud Architect",
        "department": "Enterprise Cloud",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 6.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Architect cost-efficient GCP and AWS hybrid cloud environments with automated IaC governance.",
        "responsibilities": [
            "Design resilient VPC networking and multi-cluster service meshes",
            "Standardize Terraform state management and IAM least-privilege policies",
            "Guide engineering teams on container portability and FinOps",
        ],
        "required_skills": ["GCP", "AWS", "Terraform", "Kubernetes", "System Design", "Docker"],
        "preferred_skills": ["Linux", "CI/CD", "Python"],
    },
    {
        "job_id": "job-bench-041",
        "role_family": "Cybersecurity & AppSec",
        "title": "Senior Application Security Engineer",
        "department": "Product Security",
        "location": "San Francisco, CA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Cybersecurity or CS",
        "description": "Secure FastAPI microservices, file upload pipelines, and React clients against OWASP Top 10 threats.",
        "responsibilities": [
            "Perform threat modeling and code audits for document/video upload parsers",
            "Enforce OAuth2, API key authentication, and strict MIME validation",
            "Integrate automated SAST/DAST gates into CI/CD workflows",
        ],
        "required_skills": ["Python", "FastAPI", "REST APIs", "CI/CD", "Linux", "OAuth2"],
        "preferred_skills": ["Docker", "Kubernetes", "System Design"],
    },
    {
        "job_id": "job-bench-042",
        "role_family": "Cybersecurity & AppSec",
        "title": "Cloud Security & IAM Specialist",
        "department": "Security Architecture",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Information Security",
        "description": "Harden AWS/Kubernetes workloads, TLS configurations, and secrets management across cloud accounts.",
        "responsibilities": [
            "Automate cloud compliance checks using Python and Terraform",
            "Audit container runtime isolation and network segmentation",
            "Lead vulnerability triage and incident response playbooks",
        ],
        "required_skills": ["AWS", "Kubernetes", "Docker", "Linux", "Terraform", "Python"],
        "preferred_skills": ["CI/CD", "Bash", "OAuth2"],
    },
    {
        "job_id": "job-bench-043",
        "role_family": "Cybersecurity & AppSec",
        "title": "Privacy & AI Governance Security Analyst",
        "department": "Trust & Privacy",
        "location": "Washington, DC / Hybrid",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Cybersecurity or Data Privacy",
        "description": "Audit PII redaction engines, demographic proxy scrubbing, and encrypted candidate data stores.",
        "responsibilities": [
            "Validate zero PII leakage in anonymized recruiter review views",
            "Test MongoDB TLS enforcement and access-control boundaries",
            "Maintain audit logs and regulatory compliance documentation",
        ],
        "required_skills": ["Python", "Linux", "SQL", "MongoDB", "REST APIs", "Bash"],
        "preferred_skills": ["Docker", "FastAPI", "OAuth2"],
    },
    {
        "job_id": "job-bench-044",
        "role_family": "QA Automation & Database Ops",
        "title": "Principal SDET & API Test Architect",
        "department": "Quality Engineering",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Build automated PyTest, Selenium, and CI/CD regression suites for ML-powered web platforms.",
        "responsibilities": [
            "Design offline-safe mock/stub harnesses for transformer and ASR endpoints",
            "Automate end-to-end UI and REST API validation pipelines",
            "Track flaky tests, latency regressions, and code coverage gates",
        ],
        "required_skills": ["Python", "PyTest", "Selenium", "REST APIs", "CI/CD", "Docker"],
        "preferred_skills": ["FastAPI", "TypeScript", "Linux"],
    },
    {
        "job_id": "job-bench-045",
        "role_family": "QA Automation & Database Ops",
        "title": "Senior PostgreSQL & MongoDB Reliability DBA",
        "department": "Data Reliability",
        "location": "Austin, TX",
        "employment_type": "Full-time",
        "experience_years_min": 5.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Manage high-availability MongoDB Atlas and PostgreSQL clusters, indexing strategies, and failover.",
        "responsibilities": [
            "Tune compound indexes and query execution plans for candidate search",
            "Automate backup verification, TLS rotation, and schema migrations",
            "Collaborate with backend teams on zero-downtime data modeling",
        ],
        "required_skills": ["PostgreSQL", "MongoDB", "SQL", "Linux", "Docker", "Python"],
        "preferred_skills": ["AWS", "Terraform", "Bash"],
    },
    {
        "job_id": "job-bench-046",
        "role_family": "QA Automation & Database Ops",
        "title": "ML Pipeline QA & Performance Engineer",
        "department": "AI Quality",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Software Engineering",
        "description": "Validate NLP extraction accuracy, deterministic fallbacks, and throughput SLAs under load.",
        "responsibilities": [
            "Build synthetic edge-case fixtures (PDF/DOCX/scanned OCR/video)",
            "Benchmark CPU/GPU inference latency across embedding models",
            "Enforce automated regression gates in GitHub Actions",
        ],
        "required_skills": ["Python", "PyTest", "FastAPI", "NLP", "CI/CD", "Docker"],
        "preferred_skills": ["Scikit-Learn", "Linux", "REST APIs"],
    },
    {
        "job_id": "job-bench-047",
        "role_family": "Mobile & Embedded Edge",
        "title": "Senior Cross-Platform Mobile Engineer (Flutter)",
        "department": "Mobile Experience",
        "location": "San Diego, CA / Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Create responsive candidate interview recording and status tracking mobile apps using Flutter.",
        "responsibilities": [
            "Implement smooth camera/audio capture and chunked REST uploads",
            "Maintain offline state synchronization and local caching",
            "Collaborate with backend teams on low-latency API contracts",
        ],
        "required_skills": ["Flutter", "REST APIs", "CI/CD", "TypeScript", "JavaScript"],
        "preferred_skills": ["Swift", "Kotlin", "Docker"],
    },
    {
        "job_id": "job-bench-048",
        "role_family": "Mobile & Embedded Edge",
        "title": "Native iOS & Video Capture Engineer (Swift)",
        "department": "Mobile Video",
        "location": "Los Angeles, CA",
        "employment_type": "Full-time",
        "experience_years_min": 4.0,
        "education_level": "Bachelor's in Computer Science",
        "description": "Build native iOS video interview recording, on-device speech preprocessing, and secure upload modules.",
        "responsibilities": [
            "Optimize AVFoundation video/audio encoding for Whisper compatibility",
            "Implement OAuth2 keychain session security and background uploads",
            "Profile memory and battery efficiency across iOS devices",
        ],
        "required_skills": ["Swift", "REST APIs", "OAuth2", "CI/CD", "Computer Vision"],
        "preferred_skills": ["Python", "Flutter", "C++"],
    },
    {
        "job_id": "job-bench-049",
        "role_family": "Mobile & Embedded Edge",
        "title": "Android & Edge Inference Engineer (Kotlin)",
        "department": "Mobile AI",
        "location": "Remote",
        "employment_type": "Full-time",
        "experience_years_min": 3.0,
        "education_level": "Bachelor's in Computer Engineering",
        "description": "Integrate on-device quantized neural models and real-time audio telemetry in Android Kotlin apps.",
        "responsibilities": [
            "Run quantized ONNX/PyTorch mobile models on Android edge devices",
            "Stream real-time audio/video metadata to FastAPI backends",
            "Write automated unit and instrumentation tests in CI/CD",
        ],
        "required_skills": ["Kotlin", "Android", "REST APIs", "Deep Learning", "C++"],
        "preferred_skills": ["Python", "PyTorch", "CI/CD"],
    },
    {
        "job_id": "job-bench-050",
        "role_family": "Mobile & Embedded Edge",
        "title": "Embedded C++ & Edge Computer Vision Architect",
        "department": "Edge Systems",
        "location": "Boston, MA",
        "employment_type": "Full-time",
        "experience_years_min": 5.0,
        "education_level": "Master's or Bachelor's in ECE / CS",
        "description": "Architect real-time embedded Linux computer vision pipelines in modern C++, OpenCV, and PyTorch.",
        "responsibilities": [
            "Optimize C++ multi-threaded frame capture and OpenCV preprocessing",
            "Export and quantize PyTorch vision models for embedded accelerators",
            "Maintain deterministic real-time Linux builds and hardware tests",
        ],
        "required_skills": ["C++", "Linux", "OpenCV", "Computer Vision", "PyTorch", "Python"],
        "preferred_skills": ["Deep Learning", "Docker", "System Design"],
    },
]

# Non-relevant domain profiles used for out-of-domain negatives & keyword-stuffed negatives
DECOY_PROFILES = [
    {
        "role": "Corporate Hospitality & Culinary Operations Manager",
        "skills": ["Menu Planning", "Inventory Control", "Food Safety", "Vendor Negotiation", "Staff Scheduling"],
        "bullets": [
            "Managed kitchen operations, supplier contracts, and banquet logistics for 300-seat venues.",
            "Reduced perishable inventory waste by 18% through weekly supplier demand forecasting.",
        ],
        "degree": "Associate Degree in Hospitality Management",
    },
    {
        "role": "Retail Store Supervisor & Merchandising Coordinator",
        "skills": ["Point of Sale", "Visual Merchandising", "Customer Service", "Cash Reconciliation", "Loss Prevention"],
        "bullets": [
            "Supervised 14 floor associates, coordinated seasonal floor resets, and handled daily register audits.",
            "Improved customer satisfaction survey scores through streamlined checkout workflows.",
        ],
        "degree": "Bachelor of Arts in Business Administration",
    },
    {
        "role": "Digital Marketing & Social Media Campaign Specialist",
        "skills": ["SEO", "Google Ads", "Content Calendars", "Copywriting", "Email Newsletters"],
        "bullets": [
            "Managed paid social media campaigns and newsletter funnels across B2C consumer segments.",
            "Coordinated influencer partnerships and tracked click-through conversion rates.",
        ],
        "degree": "Bachelor of Arts in Marketing and Communications",
    },
    {
        "role": "Administrative Office Coordinator & Accounts Clerk",
        "skills": ["Bookkeeping", "Spreadsheet Reconciliation", "Travel Scheduling", "Invoice Processing", "Filing"],
        "bullets": [
            "Processed monthly vendor invoices, expense reports, and executive calendar coordination.",
            "Maintained physical and digital office compliance records for regional branches.",
        ],
        "degree": "Bachelor of Commerce in Accounting",
    },
]

COMPANIES = [
    "Vertex Labs", "Aether Systems", "NorthStar Cloud", "Cobalt Data", "Lumen Analytics",
    "Cascade Robotics", "Beacon Security", "HarborTech", "Pulse Digital", "Summit Software",
]
UNIVERSITIES = [
    "State University of Technology", "Pacific Institute of Engineering",
    "Midwest Technical University", "Atlantic Polytechnic Institute", "Metro Science College",
]


def _infer_role_family(jd: Dict[str, Any]) -> str:
    if jd.get("role_family"):
        return jd["role_family"]
    title = jd.get("title", "").lower()
    if any(k in title for k in ("ai", "ml", "nlp", "vision", "mlops", "generative")):
        return "AI / ML & NLP"
    if any(k in title for k in ("full-stack", "frontend", "react")):
        return "Full-Stack & Frontend"
    if any(k in title for k in ("backend", "distributed")):
        return "Backend & Distributed Systems"
    if any(k in title for k in ("data scientist", "data", "analytics")):
        return "Data Science & Data Engineering"
    if any(k in title for k in ("devops", "sre", "cloud")):
        return "Cloud, DevOps & SRE"
    if any(k in title for k in ("security", "cyber", "pentester")):
        return "Cybersecurity & AppSec"
    if any(k in title for k in ("qa", "sdet", "database")):
        return "QA Automation & Database Ops"
    if any(k in title for k in ("mobile", "embedded", "edge")):
        return "Mobile & Embedded Edge"
    return "Backend & Distributed Systems"


def _paraphrase_skill(skill: str, rng: random.Random) -> str:
    options = SKILL_PARAPHRASES.get(skill)
    if options:
        return rng.choice(options)
    return f"production engineering with {skill}"


def _build_strong_fit_resume(
    cand_idx: int,
    jd: Dict[str, Any],
    rng: random.Random,
) -> str:
    """Relevance = 2: Strong alignment with paraphrased skills, matching years, and relevant projects."""
    req = list(jd.get("required_skills", []))
    pref = list(jd.get("preferred_skills", []))
    min_exp = max(3, int(round(jd.get("experience_years_min", 3))))
    years = min_exp + rng.randint(1, 3)

    # Mix paraphrased descriptions with subset of canonical skills so semantic models shine
    paraphrased_reqs = [_paraphrase_skill(s, rng) for s in req]
    chosen_skills = req[: max(3, len(req) - 1)] + pref[:2]
    rng.shuffle(chosen_skills)

    company1 = rng.choice(COMPANIES)
    company2 = rng.choice([c for c in COMPANIES if c != company1])
    uni = rng.choice(UNIVERSITIES)
    edu_level = jd.get("education_level", "Master's Degree in Computer Science")
    resp = jd.get("responsibilities", ["Delivered scalable production software systems."])

    return (
        f"CANDIDATE-{cand_idx:04d}\n"
        f"candidate{cand_idx:04d}@anonymized.example | Remote\n\n"
        f"SUMMARY\n"
        f"Experienced {jd['title']} specialist with {years}+ years delivering production solutions. "
        f"Core focus includes {paraphrased_reqs[0]} and {paraphrased_reqs[min(1, len(paraphrased_reqs)-1)]}.\n\n"
        f"TECHNICAL SKILLS\n"
        f"{', '.join(chosen_skills)}\n\n"
        f"WORK EXPERIENCE\n"
        f"Senior Engineer | {company1} (2022 - Present)\n"
        f"- Designed and operated {paraphrased_reqs[0]} achieving {rng.randint(25, 65)}% latency improvement.\n"
        f"- {resp[0]}\n"
        f"- Collaborated on {paraphrased_reqs[-1]} and automated deployment verification.\n\n"
        f"Software Specialist | {company2} (2019 - 2022)\n"
        f"- Implemented {paraphrased_reqs[min(2, len(paraphrased_reqs)-1)]} across production workloads.\n"
        f"- Built measurable engineering telemetry and automated test suites.\n\n"
        f"EDUCATION\n"
        f"{edu_level} | {uni}, {rng.randint(2016, 2021)}\n"
    )


def _build_partial_fit_resume(
    cand_idx: int,
    jd: Dict[str, Any],
    adjacent_jd: Dict[str, Any],
    rng: random.Random,
) -> str:
    """Relevance = 1: Partial skill overlap (~40-50%) or junior tenure / adjacent role."""
    req = list(jd.get("required_skills", []))
    adj_req = list(adjacent_jd.get("required_skills", []))
    half = max(2, len(req) // 2)
    partial_skills = req[:half] + [s for s in adj_req if s not in req][:3]
    rng.shuffle(partial_skills)

    years = max(1, int(round(jd.get("experience_years_min", 3))) - 2)
    company = rng.choice(COMPANIES)
    uni = rng.choice(UNIVERSITIES)

    return (
        f"CANDIDATE-{cand_idx:04d}\n"
        f"candidate{cand_idx:04d}@anonymized.example | Hybrid\n\n"
        f"SUMMARY\n"
        f"Early-career {adjacent_jd['title']} transitioning toward {jd['title']} with {years} years of experience. "
        f"Familiar with {_paraphrase_skill(partial_skills[0], rng)} and foundational tooling.\n\n"
        f"TECHNICAL SKILLS\n"
        f"{', '.join(partial_skills)}\n\n"
        f"WORK EXPERIENCE\n"
        f"Associate Engineer | {company} (2024 - Present)\n"
        f"- Contributed to internal modules using {_paraphrase_skill(partial_skills[0], rng)}.\n"
        f"- Assisted senior engineers with bug fixes, documentation, and basic scripting.\n\n"
        f"EDUCATION\n"
        f"Bachelor's Degree in Computer Science | {uni}, {rng.randint(2021, 2024)}\n"
    )


def _build_keyword_stuffed_negative_resume(
    cand_idx: int,
    jd: Dict[str, Any],
    rng: random.Random,
) -> str:
    """
    Relevance = 0 (Hard / Keyword-Stuffed Negative):
    Non-engineering / unrelated background that appends a raw JD keyword dump at the bottom.
    Lexical TF-IDF/BM25 are fooled by exact token repetition; contextual models reject mismatch.
    """
    decoy = rng.choice(DECOY_PROFILES)
    stuffed_keywords = list(jd.get("required_skills", [])) + list(jd.get("preferred_skills", []))
    # Repeat a couple of buzzwords to trap lexical frequency baselines
    buzz_dump = ", ".join(stuffed_keywords + stuffed_keywords[:3])

    return (
        f"CANDIDATE-{cand_idx:04d}\n"
        f"candidate{cand_idx:04d}@anonymized.example | Onsite\n\n"
        f"SUMMARY\n"
        f"{decoy['role']} with 2 years of non-technical operational coordination experience.\n\n"
        f"TECHNICAL SKILLS\n"
        f"{', '.join(decoy['skills'])}\n\n"
        f"WORK EXPERIENCE\n"
        f"{decoy['role']} | Regional Services Group (2022 - 2024)\n"
        f"- {decoy['bullets'][0]}\n"
        f"- {decoy['bullets'][1]}\n\n"
        f"EDUCATION\n"
        f"{decoy['degree']} | {rng.choice(UNIVERSITIES)}, {rng.randint(2018, 2023)}\n\n"
        f"INTERESTS & SEARCH TAGS\n"
        f"Interested in learning: {buzz_dump}.\n"
    )


def _build_out_of_domain_negative_resume(
    cand_idx: int,
    unrelated_jd: Dict[str, Any],
    rng: random.Random,
) -> str:
    """Relevance = 0: Legitimate resume from a completely different role family."""
    skills = list(unrelated_jd.get("required_skills", []))
    company = rng.choice(COMPANIES)
    uni = rng.choice(UNIVERSITIES)
    para = _paraphrase_skill(skills[0], rng) if skills else "specialized domain tooling"

    return (
        f"CANDIDATE-{cand_idx:04d}\n"
        f"candidate{cand_idx:04d}@anonymized.example | Remote\n\n"
        f"SUMMARY\n"
        f"Dedicated {unrelated_jd['title']} with {rng.randint(3, 6)} years specializing in {para}.\n\n"
        f"TECHNICAL SKILLS\n"
        f"{', '.join(skills)}\n\n"
        f"WORK EXPERIENCE\n"
        f"{unrelated_jd['title']} | {company} (2021 - Present)\n"
        f"- Executed domain projects centered on {para}.\n"
        f"- {unrelated_jd.get('responsibilities', ['Maintained operational systems'])[0]}\n\n"
        f"EDUCATION\n"
        f"{unrelated_jd.get('education_level', 'Bachelor Degree')} | {uni}, {rng.randint(2017, 2022)}\n"
    )


def _write_minimal_pdf(text: str, out_path: Path) -> None:
    """Writes a minimal valid single-page PDF 1.4 file containing selectable ASCII text."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    escaped = []
    for ln in lines[:42]:
        safe = ln.encode("ascii", "ignore").decode("ascii")
        safe = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped.append(safe)

    stream_cmds = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
    for i, ln in enumerate(escaped):
        if i == 0:
            stream_cmds.append(f"({ln}) Tj")
        else:
            stream_cmds.append(f"T* ({ln}) Tj")
    stream_cmds.append("ET")
    stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
        + stream_bytes
        + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    out_path.write_bytes(bytes(pdf))


def _write_sample_docx(text: str, out_path: Path) -> None:
    import docx

    doc = docx.Document()
    for line in text.splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.save(str(out_path))


def generate_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing 25 JDs + combine with 25 additional JDs = 50 JDs
    with open(BENCHMARK_25_PATH, "r", encoding="utf-8") as f:
        base_25 = json.load(f)

    all_jds: List[Dict[str, Any]] = []
    for jd in base_25:
        item = dict(jd)
        item["role_family"] = _infer_role_family(item)
        all_jds.append(item)

    for jd in ADDITIONAL_25_JDS:
        item = dict(jd)
        item.setdefault(
            "scoring_weights",
            {
                "skill_match": 0.35,
                "experience_match": 0.25,
                "education_match": 0.05,
                "semantic_fit": 0.10,
                "multimodal_presentation": 0.10,
                "sentiment_engagement": 0.05,
                "claim_credibility": 0.10,
            },
        )
        item.setdefault("status", "open")
        all_jds.append(item)

    assert len(all_jds) == 50, f"Expected 50 JDs, got {len(all_jds)}"

    with open(DATASET_DIR / "jds.json", "w", encoding="utf-8") as f:
        json.dump(all_jds, f, indent=2)

    # 2. Generate 500 unique resumes (10 per JD: 3 strong=2, 3 partial=1, 2 keyword_stuffed=0, 2 out_of_domain=0)
    rows: List[Dict[str, Any]] = []
    cand_counter = 1
    seen_texts = set()

    for jd_idx, jd in enumerate(all_jds):
        same_family = [j for j in all_jds if j["role_family"] == jd["role_family"] and j["job_id"] != jd["job_id"]]
        diff_family = [j for j in all_jds if j["role_family"] != jd["role_family"]]

        plan: List[Tuple[int, str]] = [
            (2, "strong_fit"),
            (2, "strong_fit"),
            (2, "strong_fit"),
            (1, "partial_fit"),
            (1, "partial_fit"),
            (1, "partial_fit"),
            (0, "keyword_stuffed_negative"),
            (0, "keyword_stuffed_negative"),
            (0, "out_of_domain_negative"),
            (0, "out_of_domain_negative"),
        ]

        for rel, fit_type in plan:
            if fit_type == "strong_fit":
                txt = _build_strong_fit_resume(cand_counter, jd, rng)
            elif fit_type == "partial_fit":
                adj = rng.choice(same_family) if same_family else jd
                txt = _build_partial_fit_resume(cand_counter, jd, adj, rng)
            elif fit_type == "keyword_stuffed_negative":
                txt = _build_keyword_stuffed_negative_resume(cand_counter, jd, rng)
            else:
                unrel = rng.choice(diff_family)
                txt = _build_out_of_domain_negative_resume(cand_counter, unrel, rng)

            # Ensure global uniqueness
            while txt in seen_texts:
                txt += f"\nRef: #{cand_counter}-{rng.randint(100, 999)}\n"
            seen_texts.add(txt)

            resume_id = f"res_{cand_counter:04d}"
            (RESUMES_DIR / f"{resume_id}.txt").write_text(txt, encoding="utf-8")

            # Write 3 sample PDFs and 3 sample DOCX files for parsing demos
            if cand_counter <= 3:
                _write_minimal_pdf(txt, SAMPLES_DIR / f"{resume_id}.pdf")
                _write_sample_docx(txt, SAMPLES_DIR / f"{resume_id}.docx")

            rows.append({
                "jd_id": jd["job_id"],
                "resume_id": resume_id,
                "relevance": rel,
                "role_family": jd["role_family"],
                "fit_type": fit_type,
            })
            cand_counter += 1

    # 3. 5-fold GroupKFold split grouped by jd_id
    gkf = GroupKFold(n_splits=5)
    groups = [r["jd_id"] for r in rows]
    dummy_x = list(range(len(rows)))

    fold_assignments: Dict[int, int] = {}
    splits_payload: Dict[str, Any] = {"n_splits": 5, "seed": seed, "folds": {}}

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(dummy_x, groups=groups)):
        for i in test_idx:
            fold_assignments[i] = fold_idx
        train_jds = sorted(list({rows[i]["jd_id"] for i in train_idx}))
        test_jds = sorted(list({rows[i]["jd_id"] for i in test_idx}))
        splits_payload["folds"][f"fold_{fold_idx}"] = {
            "train_jds": train_jds,
            "test_jds": test_jds,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
        }

    for i, r in enumerate(rows):
        r["fold"] = fold_assignments[i]

    labels_path = DATA_DIR / "labels.csv"
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["jd_id", "resume_id", "relevance", "role_family", "fit_type", "fold"]
        )
        writer.writeheader()
        writer.writerows(rows)

    splits_path = SPLITS_DIR / "group_kfold_5.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits_payload, f, indent=2)

    rel_counts = {rel: sum(1 for r in rows if r["relevance"] == rel) for rel in (0, 1, 2)}
    role_counts: Dict[str, int] = {}
    for jd in all_jds:
        role_counts[jd["role_family"]] = role_counts.get(jd["role_family"], 0) + 1

    summary = {
        "total_jds": len(all_jds),
        "total_resumes": len(rows),
        "relevance_distribution": rel_counts,
        "role_family_jd_counts": role_counts,
        "folds": 5,
        "seed": seed,
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic 500x50 benchmark dataset.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = generate_dataset(seed=args.seed)
    print(json.dumps(stats, indent=2))
