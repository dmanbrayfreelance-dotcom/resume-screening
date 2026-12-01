# IEEE Base Paper Reproduction Mapping

**Reference Paper:** Čeović et al., *"Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation"*, *IEEE Access*, Vol. 14, pp. 106601–106614, 2026 (`DOI: 10.1109/ACCESS.2026.3709651`).

Because the IEEE authors evaluated on proprietary corporate IT recruitment records, paid OpenAI `o4-mini` LLM paraphrase generation, and multi-GPU training, our implementation reproduces the paper's core architecture in a **laptop/Colab-feasible simplified form** while documenting every methodological simplification and omission transparently.

---

## 1. Component-by-Component Verification Table

| Paper Component (Čeović et al., 2026) | Status | Our Implementation & Code Location | Justification (Hardware, Cost, Data) |
|---|---|---|---|
| **Structured 4-Field Resume & 3-Field JD Decomposition** (`summary, skills, experience, education` & JD equivalents) | **Reproduced** | [model.py](../backend/app/services/nlp/multiview/model.py) (`extract_resume_fields`, `extract_jd_fields`) + [resume_parser.py](../backend/app/services/ingestion/resume_parser.py) | Directly mirrors Section III-A section extraction with regex section heuristics and NLTK normalization. |
| **Shared BERT Field Encoder (`bert-base-uncased`, 768-d mean pooling)** | **Reproduced** | `MultiviewDualEncoder` in [model.py](../backend/app/services/nlp/multiview/model.py) and `BertEncoder` in [bert_encoder.py](../backend/app/services/nlp/bert_encoder.py) | Matches paper backbone (`bert-base-uncased`, L2-normalized mean pooling, 768-d). |
| **Role-Aware Learnable Field-Type Embeddings** | **Reproduced** | `HierarchicalFieldAggregator.field_type_emb` (`nn.Embedding(7, 768)`) in [model.py](../backend/app/services/nlp/multiview/model.py) | Assigns distinct learned role embeddings to each resume/JD section before Transformer fusion. |
| **Hierarchical Transformer Field Aggregator + Pooling** | **Reproduced (CPU-cached by default; end-to-end via flag)** | `HierarchicalFieldAggregator` (`nn.TransformerEncoderLayer`, `nhead=8`, `num_layers=1`, `dropout=0.1`, residual skip + masked mean pool) | Matches paper's lightweight 1-layer, 8-head fusion module; trains fast on cached BERT field vectors (`--full`) or end-to-end top layers (`--finetune-backbone` / `train_colab.ipynb`). |
| **Contrastive InfoNCE Loss ($\tau = 0.1$)** | **Reproduced** | `multiview_contrastive_loss` in [model.py](../backend/app/services/nlp/multiview/model.py) | In-batch symmetric/row-wise cross-entropy over L2-normalized JD and resume embeddings scaled by `temperature=0.1`. |
| **Multiview Alignment Loss ($\mathcal{L}_{\text{InfoNCE}} + \lambda \mathcal{L}_{\text{MSE}}$)** | **Reproduced** | `multiview_contrastive_loss` (`lambda_align=0.5`) pulling original and paraphrased resume views together | Reproduces Eq. (3) multi-view regularization across all positive pairs. |
| **Hard Negative Mining** | **Simplified** | `_mine_hard_negatives` in [train_multiview.py](../experiments/train_multiview.py) mines top-`k=2` BM25 irrelevant resumes (`relevance=0`) per training JD | Paper uses 5 manually curated / RUM-mined hard negatives per job; BM25 mining within training folds provides automated hard negatives (`k=2`) without manual annotation or proprietary logs. |
| **Paraphrase Augmentation View Generation** | **Simplified** | `paraphrase_resume_fields` in [augmenter.py](../backend/app/services/nlp/multiview/augmenter.py) (synonym/skill-alias replacement, sentence shuffling; LLM gated by `use_llm_paraphrase=false`) | Paper calls paid `o4-mini` LLM API for every resume; we default to deterministic offline rule/synonym augmentation to avoid API cost and guarantee offline reproducibility. |
| **Exponential Role Temporal Decay ($\gamma = 0.5$)** | **Omitted / Simplified** | Static field embeddings over full `experience` section; adjustable `experience_match` slider in hybrid mode | Paper dates every historical job role explicitly in structured HR XML records; unconstrained PDF/DOCX uploads lack reliable per-role end-date spans on every entry. |
| **5-Fold GroupKFold Cross-Validation by `jd_id`** | **Reproduced (1 seed = 42)** | [generate_dataset.py](../data/generate_dataset.py), `data/splits/group_kfold_5.json`, [check_leakage.py](../data/check_leakage.py), `train_multiview.py` | Strictly isolates JDs across folds (`0` JD overlap, `500` unique SHA-256 hashes); run with 1 seed (`42`) instead of 5 seeds for CPU feasibility. |
| **Evaluation Datasets (Curated IT Corporate Dataset + RJDB + ConFit/DPGNN/InEXIT Baselines)** | **Omitted / Substituted** | Synthetic anonymized 500-resume × 50-JD dataset + `BM25`, `TF-IDF`, `Word2Vec`, `BERT`, `MiniLM` baselines ([run_baselines.py](../experiments/run_baselines.py)) | Paper's corporate dataset is private/proprietary and RJDB + third-party ConFit/DPGNN/InEXIT implementations require multi-GPU / unpublished splits. |
| **End-to-End LLM-Scale Transformer Fine-Tuning (`512` tokens, all layers, Colab/Server GPU)** | **Simplified (`--full` caches fields; `--finetune-backbone` optional on GPU)** | [train_multiview.py](../experiments/train_multiview.py) & [train_colab.ipynb](../experiments/train_colab.ipynb) | Caching BERT (`max_length=96`) lets the full 5-fold + 4-variant ablation finish on a CPU laptop in ~35–40 min; unfreezing top BERT layers (`--finetune-backbone`) is ready for Google Colab T4 GPU. |

---

## 2. How to Reproduce Locally or on Colab T4

```powershell
# CPU / Laptop Reproduction (cached bert-base-uncased fields + trained aggregator)
$env:HF_HUB_OFFLINE="1"
python experiments/train_multiview.py --quick   # ~2-3 min smoke test (fold_0 subset)
python experiments/train_multiview.py --full    # ~35-45 min full 5-fold + 4-variant ablation

# End-to-End GPU Fine-Tuning (unfreezes top 2 BERT layers; see experiments/train_colab.ipynb)
python experiments/train_multiview.py --full --finetune-backbone
```

Once trained, enable the reproduced model inside the backend API by setting `EMBEDDING_BACKEND=finetuned` in `.env` (verified in live E2E walkthrough with checkpoint `models/multiview/multiview_best.pt`).
