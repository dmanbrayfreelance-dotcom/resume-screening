# Audit Report 03: IEEE Base Paper Methodology Verification & Comparison

**Audit Date:** 2026-11-29  
**Auditor:** IEEE Research Reviewer & Machine Learning Research Auditor  
**Reference Base Paper:** Čeović et al., *"Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation"*, IEEE Access, Vol. 14, pp. 106601–106614, 2026. DOI: `10.1109/ACCESS.2026.3709651`  
**Our Implementation:** Multimodal Resume Intelligence & Screening Studio (`backend/app/services/`)  

---

## 1. IEEE Base Paper Deep Analysis

### 1.1 Research Problem Addressed in Base Paper
Matching resumes to job descriptions is challenging due to:
1. **Lexical Ambiguity & Term Inconsistency:** Different phrases and abbreviations denote identical skills (e.g., "K8s" vs. "Kubernetes", "deep learning" vs. "neural network modeling").
2. **Structural Heterogeneity:** Resumes vary wildly in formatting, section ordering, and depth of descriptions.
3. **Severe Label Sparsity:** Real recruitment data with gold-standard person–job fit labels is proprietary, highly sensitive, and scarce.
4. **Failure of Lexical / Early Neural Systems:** BM25 fails on semantic synonyms; basic dual encoders fail to discriminate "near-miss" or hard-negative candidates who possess the right keywords but incorrect experience levels.

### 1.2 Base Paper Proposed Methodology
The base paper introduces a multi-stage dual-encoder architecture:
1. **Structured Document Modeling:** Both resumes and job postings are divided into canonical fields: `summary`, `skills`, `experience`, and `education`.
2. **Hierarchical Transformer Fusion:** Token sequences from each section (up to 512 tokens) are encoded using `bert-base-uncased`, mean-pooled to field embeddings ($d=768$), and passed through a single-layer Transformer encoder (8 attention heads, dropout 0.1) followed by a linear projection.
3. **Role-Aware Precomputed Resume Embeddings:** Combines domain-specific section weights with a temporal exponential decay factor ($\gamma = 0.5$) applied to past work experiences:
   $$e_{\text{pre}} = \sum_{k} w_{\text{role}}(k) \cdot e_k$$
   where recent job roles carry greater weight than older roles.
4. **Multiview Contrastive Learning:** Generates alternate paraphrased views of resumes using LLMs (o4-mini) and trains the dual encoder with a combined objective:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + \lambda \mathcal{L}_{\text{align}} + \mu \mathcal{L}_{\text{hard\_neg}}$$
   where $\lambda = 0.5$ enforces consistency between original and paraphrased views via Mean Squared Error (MSE), and hard negatives (5 curated per role) are explicitly penalized.
5. **Inference Efficiency:** Resumes are pre-encoded into cached vector representations; at query time, matching reduces to an instantaneous dot product / cosine similarity over indexed embeddings.

### 1.3 Base Paper Experimental Setup & Baselines
- **Datasets:**
  - **Authors' Curated Dataset:** IT domain roles in English, evaluated under 5-fold GroupKFold cross-validation across 5 random seeds (split by Job ID) with 5 manually annotated hard negatives per job.
  - **RJDB Benchmark:** Public Recruitment Job-Resume Database evaluated against 100 candidate pools per job (1 positive match, 1 hard negative).
- **Baselines Evaluated:** BM25 (lexical), InEXIT (interaction-based transformer), DPGNN (directed graph neural network), ConFit (dual encoder with person-job fit), and ConFit v2 (HYRE reference resumes + RUM hard negative mining).
- **Evaluation Metrics:** Mean Average Precision (MAP), Normalized Discounted Cumulative Gain (nDCG@10), Precision at 1 (P@1), Precision at 3 (P@3), with Wilcoxon signed-rank significance testing ($p < 0.05$).

### 1.4 Base Paper Published Results
| Model | Dataset | MAP | nDCG@10 | P@1 | P@3 |
|---|---|---|---|---|---|
| **BM25** | Authors' Dataset | 0.365 | 0.608 | — | — |
| **InEXIT** | Authors' Dataset | 0.696 | — | — | — |
| **DPGNN** | Authors' Dataset | 0.742 | — | — | — |
| **ConFit** | Authors' Dataset | 0.780 | 0.879 | — | — |
| **ConFit v2 (HYRE)** | Authors' Dataset | 0.800 | 0.885 | — | — |
| **Čeović et al. (Full Model)** | **Authors' Dataset** | **0.852 ± 0.012** | **0.922 ± 0.008** | **0.834 ± 0.015** | **0.811 ± 0.014** |
| **BM25** | RJDB Benchmark | 0.787 | — | — | — |
| **ConFit** | RJDB Benchmark | 0.841 | 0.850 | — | — |
| **ConFit v2 (HYRE+RUM)** | RJDB Benchmark | 0.835 | 0.848 | — | — |
| **Čeović et al. (Full Model)** | **RJDB Benchmark** | **0.892 ± 0.009** | **0.883 ± 0.007** | **0.871 ± 0.011** | — |

---

## 2. Component-by-Component Comparison Matrix

| Component | IEEE Base Paper (Čeović et al. 2026) | Our Implementation (`resume-screening`) | Methodological Nature | Scientific Justification & Impact |
|---|---|---|---|---|
| **Primary Goal** | Offline pairwise ranking retrieval benchmark | End-to-end interactive recruitment screening studio | **Extended Implementation** | Base paper focuses solely on offline retrieval benchmarking; our project builds an operational, production-ready software system with UI and APIs. |
| **Text Segmentation** | 4 sections: Summary, Skills, Experience, Education | 4 sections: Summary, Skills, Experience/Projects, Education | **Exact Reproduction** | Identical section decomposition in `resume_parser.py:165-200`. |
| **Base Language Model** | `bert-base-uncased` (768-d, 110M params) fine-tuned with contrastive loss | `all-MiniLM-L6-v2` (384-d, 22M params) zero-shot + deterministic n-gram hash projection | **Adapted Implementation** | Replaced 768-d BERT with distilled MiniLM for CPU low-latency execution (<0.3s vs >1.2s per resume) and offline resilience. |
| **Section Weighting** | Role-conditional static section weights ($w_{\text{role}}$) + temporal decay ($\gamma=0.5$) | Configurable rubric weights per job ($w_{\text{skills}}, w_{\text{exp}}, w_{\text{edu}}, w_{\text{sem}}$) patched via API | **Adapted Implementation** | Replaces static paper weights with recruiter-configurable rubric weights dynamically adjustable via UI sliders. |
| **Contrastive Training Pipeline** | PyTorch training script with InfoNCE loss, temperature $\tau=0.1$, AdamW lr $1\times 10^{-5}$ | Pre-trained inference engine + deterministic hash fallback; training pipeline not implemented | **Omitted Component** | Model retraining pipeline and contrastive loss training loop are omitted. The system executes zero-shot / frozen embedding matching. |
| **LLM Paraphrase Augmentation** | o4-mini prompts generating synthetic alternative views of resumes during training | Not used for embedding training; used conceptually in sample resume generation | **Omitted Component** | The offline LLM paraphrase contrastive training loop is absent; the application relies on pre-trained embedding spaces. |
| **Multi-Modal Screening** | None. Strictly text-based (PDF text extraction) | Full multimodal pipeline: OpenAI Whisper ASR, audio prosody, video sentiment, and eye engagement | **New Contribution (Enhancement)** | Substantial extension beyond the paper: video and speech signals are ingested and processed. |
| **Cross-Modal Claim Verification** | None. Not present in base paper | Cross-checks verbal claims against written resume text (tenure inflation, unbacked executive titles) | **New Contribution (Enhancement)** | Novel capability in `claim_verifier.py:63-180`, calculating a cross-modal credibility index [0–100]. |
| **Algorithmic Fairness & Governance** | Discussed as future work in Section V & Section I | Fully implemented in `fairness_audit.py`: demographic proxy scrubbing, batch drift, threshold sensitivity | **New Contribution (Enhancement)** | Implements fairness guardrails and explicit advisory-only enforcement that the base paper only recommended as future research. |
| **Evaluation Protocols** | 5-fold GroupKFold cross-validation on IT dataset and RJDB benchmark | Pytest unit/integration test suite (27 tests) verifying functional correctness and API contracts | **Methodological Difference** | Base paper measures ranking retrieval metrics (MAP, nDCG, P@k); codebase measures functional verification and unit regression. |

---

## 3. Methodological Categorization of Differences

### Category A: Exact Reproduction
- **Sectional Document Structure:** The segmentation of unstructured resumes into `summary`, `skills`, `experience`, and `education` directly replicates Section III-A of the base paper.
- **Cosine Metric Formulation:** Bounding cosine similarity to $[0.0, 1.0]$ for ranking candidate vectors mirrors Section III-B.

### Category B: Adapted Implementation
- **Embedding Backbone:** Switching from `bert-base-uncased` to `sentence-transformers/all-MiniLM-L6-v2`. This adaptation is justified for an operational software deployment: MiniLM runs 5× faster on standard CPU hardware while retaining high semantic clustering capability.
- **Recruiter-Configurable Rubrics:** Instead of rigid paper-defined weights, our system allows recruiters to dynamically adjust section weights through `/api/jobs/{id}/weights`.

### Category C: Extended Implementation & New Contributions
- **Speech-to-Text Ingestion (Whisper ASR):** Audio transcription of candidate interview recordings.
- **Multimodal Telemetry:** Quantitative prosody analysis (WPM, filler word ratio) and video engagement analysis.
- **Cross-Modal Claim Verification:** Automated detection of resume-speech contradictions (e.g., claiming 8 years of experience in video when resume documents only 4 years).
- **Algorithmic Fairness Guardrails:** Enforcing advisory-only status (disallowing automated rejection) and redacting demographic proxies (pronouns, older graduation years).

### Category D: Omitted Components
- **Contrastive Loss Training Loop ($\mathcal{L}_{\text{InfoNCE}} + \lambda \mathcal{L}_{\text{align}}$):** The base paper's central contribution is training a dual encoder on curated positive and hard-negative pairs. Our project utilizes off-the-shelf sentence transformer embeddings rather than fine-tuning a BERT checkpoint via contrastive loss.
- **RJDB Benchmark Evaluation:** The codebase does not include the RJDB dataset or code reproducing Čeović et al.'s MAP 0.892 benchmark score.

---

## 4. Base Paper Audit Verdict

The codebase **faithfully adapts the structured document and semantic matching philosophy** of the base paper while engineering an operational recruitment application with significant multimodal and governance extensions. However, it **does not reproduce the contrastive fine-tuning training loop or the specific benchmark datasets (RJDB / 5-fold curated IT dataset)** from the paper. These distinctions must be clearly stated in all academic submissions.
