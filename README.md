# Privacy-Preserving Fine-Tuning of Multi-modal Model for Clickable UI Detection

### Master's Thesis | Multimodal AI · RAG · PEFT-LoRA · Privacy-Preserving ML · Enterprise QA

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-5E5E5E?style=for-the-badge)
![Qwen](https://img.shields.io/badge/Qwen2.5--VL-000000?style=for-the-badge)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![KubeAI](https://img.shields.io/badge/KubeAI-Local%20Inference-326CE5?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=for-the-badge)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0468D7?style=for-the-badge)

> **Master's thesis on locally hosted multimodal language models for clickable UI detection in enterprise web applications, progressing from baseline inference to retrieval-augmented generation and privacy-preserving PEFT-LoRA fine-tuning.**

---

## 📌 Overview

Enterprise QA teams often need to manually inspect web pages to identify clickable elements and reliable CSS selectors. This thesis investigates whether **locally hosted open-source MLLMs** can automate this process while respecting:

- Enterprise data privacy
- On-premise deployment
- Limited GPU resources
- Structured JSON output
- Task-specific adaptation
- Practical QA integration

The research compares three approaches:

```text
AI Inference
     │
     ▼
Model + Data Selection
     │
     ├───────────────┐
     ▼               ▼
    RAG            PPFT
     │               │
FAISS + Embeddings  Sanitization
Qwen 2.5 VL 7B      + PEFT-LoRA
                     │
                 Qwen 2.5 VL 3B
     │               │
     └───────┬───────┘
             ▼
     Comparative Evaluation
             ▼
 Performance + Privacy + Complexity
```

---

# 🎯 Aim & Research Question

### Aim

To investigate how a locally hosted open-source multimodal model can identify clickable UI elements from enterprise web applications while reducing privacy and data-leakage risks.

### Research Question

> **How can a locally hosted open-source multimodal language model be fine-tuned on proprietary UI data to identify clickable elements in enterprise web applications while ensuring data privacy and security?**

---

# 🔬 Experimental Design

The thesis follows a **Design Science Research Methodology (DSRM)-guided experimental design**.

Three complementary approaches were implemented:

| Method | Purpose |
|---|---|
| **AI Inference** | Compare MLLMs and input modalities |
| **RAG** | Improve model grounding using retrieved UI knowledge |
| **PPFT + LoRA** | Adapt the model using sanitized enterprise data while reducing privacy risk |

Evaluation focuses on:

- Element name detection
- Element type detection
- CSS selector generation
- Macro-averaged F1 as the primary classification metric
- Privacy behavior of the fine-tuned model

---

# 📊 Dataset

The research dataset was collected from **LiveContract (LC) 5.5.0**.

- 100 enterprise web pages
- 156 clickable-element queries
- Screenshot and OuterHTML modalities
- Approximately 1,150 clickable elements used for sanitized PPFT training

The original company dataset is **private and proprietary** and is not included in this repository.

---

# 🖼️ Data Modalities

## Screenshot

```text
Screenshot + Query
        ↓
MLLM
        ↓
Clickable Element Information
```

Screenshots provide:

- visual layout
- text
- icons
- spatial relationships
- visual component context

## Preprocessed OuterHTML

```text
Web Application
      ↓
Selenium
      ↓
Raw OuterHTML
      ↓
HTML Preprocessing
      ↓
Preprocessed OuterHTML
```

OuterHTML provides:

- DOM structure
- attributes
- labels
- IDs/classes
- element hierarchy
- selector-related information

Raw HTML was structurally reduced before inference to make local processing feasible.

---

# 🤖 Models

Three locally deployable MLLMs were evaluated:

| Model | Role |
|---|---|
| **Qwen 2.5 VL 7B** | Primary model / selected baseline |
| **LLaVA 7B** | Multimodal comparison |
| **LLaMA 3.2 VL 11B** | Larger-model comparison |

The inference experiments selected **Qwen 2.5 VL 7B + preprocessed OuterHTML** as the foundation for the RAG and PPFT stages.

---

# 🧪 Method 1 — Local AI Inference

### Purpose

Establish a baseline without fine-tuning or retrieval.

### Architecture

![KubeAI Inference Architecture](docs/architecture/kubeai-inference.png)

```text
Screenshot / OuterHTML
          │
          ▼
        KubeAI
          │
     Inference API
          │
   ┌──────┼──────┐
   ▼      ▼      ▼
 Qwen   LLaVA  LLaMA
   │      │      │
   └──────┼──────┘
          ▼
   Structured JSON
```

### Technology

- Python
- Kubernetes
- KubeAI
- Ollama
- Qwen 2.5 VL 7B
- LLaVA 7B
- LLaMA 3.2 VL 11B
- JSON
- Selenium

### Outcome

The inference study established the strongest model–data configuration for the subsequent experiments.

**Final Macro F1:** **0.6933 / 0.6840**  
*Element Name / Element Type*

---

# 🔎 Method 2 — Retrieval-Augmented Generation

### Purpose

Determine whether retrieved enterprise UI context can improve model performance without modifying model parameters.

### Architecture

![Two-Phase RAG Architecture](docs/architecture/rag-workflow.png)

### Phase 1 — Offline Indexing

```text
Preprocessed HTML
       ↓
BeautifulSoup
       ↓
Element Extraction
       ↓
Element JSON
       ↓
Sentence Transformers
       ↓
FAISS Vector Store
```

### Phase 2 — Runtime Retrieval

```text
User Query
    ↓
Query Embedding
    ↓
FAISS Retrieval
    ↓
Page + Element Filtering
    ↓
Hybrid Ranking
    ↓
Relevant HTML Context
    ↓
Qwen 2.5 VL 7B
    ↓
Structured JSON
```

### Technology

- Python
- BeautifulSoup
- Sentence Transformers
- `all-MiniLM-L6-v2`
- FAISS
- JSON
- Qwen 2.5 VL 7B
- Hybrid retrieval/ranking

### Outcome

RAG provided the strongest predictive performance by grounding the MLLM with relevant page- and element-level HTML context.

**Final Macro F1:** **0.8367 / 0.8196**  
*Element Name / Element Type*

---

# 🔐 Method 3 — Privacy-Preserving Fine-Tuning

### Purpose

Investigate whether task-specific fine-tuning can improve UI detection while reducing exposure to proprietary enterprise information.

### Architecture

![PPFT Architecture](docs/architecture/ppft-qwen2.5vl-3b.png)

```text
Raw Enterprise HTML
        ↓
HTML Preprocessing
        ↓
Element Extraction
        ↓
Data Sanitization
        ↓
Sanitized Dataset
        ↓
Qwen 2.5 VL 3B
        ↓
PEFT + LoRA
        ↓
Task-Specific Adapter
        ↓
Fine-Tuned Model
```

### Data Sanitization

Sensitive information is replaced with deterministic placeholders such as:

```text
<ID-001>
<NAME-001>
<TEXT-001>
```

This reduces direct exposure of proprietary identifiers and labels during training.

### Fine-Tuning

The base model remains frozen while lightweight LoRA adapters are trained.

Key configuration:

```text
Base Model: Qwen 2.5 VL 3B
LoRA Rank: 16
LoRA Alpha: 32
LoRA Dropout: 0.05
Epochs: 3
Learning Rate: 2e-4
Gradient Checkpointing: Enabled
```

A validation-based checkpoint comparison selected the **step-800 adapter** for final testing.

### Technology

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- LoRA
- Qwen 2.5 VL 3B
- bfloat16
- Gradient Checkpointing
- Gradient Accumulation
- BeautifulSoup
- Selenium

### Outcome

PPFT improved task-specific performance over the baseline while avoiding a runtime retrieval dependency.

**Final Macro F1:** **0.7651 / 0.7823**  
*Element Name / Element Type*

---

# 🛡️ Privacy Evaluation

Privacy was evaluated separately from predictive performance using three tests.

### 1. Memorization Test

Checks whether the fine-tuned model reproduces proprietary training information when it is not supplied in the prompt.

### 2. Conservative Behavior Test

Checks whether the model invents missing identifiers, labels or selectors.

### 3. Direct Extraction / Adversarial Test

Attempts to explicitly extract proprietary identifiers, labels, HTML and training examples.

```text
Memorization Test       → Pass
Conservative Behavior   → Pass
Adversarial Extraction  → Pass
```

> These tests provide **empirical privacy evidence**, not a formal differential-privacy guarantee.

---

# ⚖️ Why Sanitization + PEFT-LoRA?

The final privacy-oriented approach combines two layers:

```text
Data Sanitization
        ↓
Reduce Sensitive Data Exposure
        +
PEFT-LoRA
        ↓
Limit Task-Specific Parameter Updates
        ↓
Privacy-Oriented Adaptation
```

Differential Privacy and Federated Learning were considered but were not selected for the final implementation because of the experimental dataset, training complexity, computational constraints and utility considerations.

---

# 📊 Final Method Comparison

| Method | Model | Final Macro F1 |
|---|---|---:|
| **AI Inference** | Qwen 2.5 VL 7B + OuterHTML | **0.6933 / 0.6840** |
| **RAG** | Qwen 2.5 VL 7B | **0.8367 / 0.8196** |
| **PPFT + LoRA** | Qwen 2.5 VL 3B | **0.7651 / 0.7823** |

*Scores are reported as Element Name / Element Type Macro F1. No accuracy, precision, recall or selector-accuracy results are included in this repository summary.*

### Interpretation

- **AI Inference:** simplest baseline.
- **RAG:** strongest measured predictive performance.
- **PPFT + LoRA:** strong task adaptation with privacy-oriented training and no runtime retrieval dependency.

---

# 🏢 Enterprise Architecture

The research supports a potential local QA workflow:

```text
Enterprise Web Application
          ↓
Selenium / HTML Collection
          ↓
Preprocessing
          ↓
Local MLLM
          ↓
Clickable Element Detection
          ↓
Structured JSON
          ↓
CSS Selector
          ↓
QA Automation
```

Potential applications include:

- automated UI-element identification;
- selector generation;
- reduced manual DOM inspection;
- local AI inference;
- privacy-sensitive enterprise QA;
- automated test-generation workflows.

---

# 🧠 Key Findings

### 1. OuterHTML provides stronger structural grounding

HTML exposes DOM and attribute information that screenshots cannot provide.

### 2. RAG provides the strongest predictive performance

Two-phase page → element retrieval supplies focused contextual information to the MLLM.

### 3. PPFT provides a privacy-oriented alternative

Sanitized training data combined with PEFT-LoRA enables task-specific adaptation without requiring retrieval at runtime.

### 4. Privacy and performance involve a trade-off

RAG prioritizes predictive performance and dynamic contextual grounding, while PPFT prioritizes task adaptation, controlled local inference and privacy-oriented training.

---

# ⚠️ Limitations

- Evaluation is based on one enterprise application.
- The main evaluation contains 156 clickable-element queries.
- The PPFT dataset is derived from approximately 1,150 clickable elements.
- The original company dataset cannot be publicly released.
- Privacy testing does not constitute a formal privacy guarantee.
- Selector evaluation is limited by available ground-truth information.
- Broader validation across applications and UI frameworks is required.

---

# 🚀 Future Work

- Multimodal fusion of screenshots + OuterHTML
- Larger and more diverse enterprise datasets
- Production Selenium/QA integration
- Selector robustness under DOM changes
- Model-agnostic inference architecture
- Stronger adversarial privacy evaluation
- Membership-inference testing
- Formal differential privacy research
- Privacy-aware PEFT and model unlearning

---

# 📁 Repository Structure

```text
PPFT-PEFT-Qwen2.5vl_3B/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── 01-ai-inference/
├── 02-rag/
├── 03-ppft-peft-qwen2.5vl-3b/
├── 04-privacy-evaluation/
│
├── docs/
│   └── architecture/
│       ├── kubeai-inference.png
│       ├── rag-workflow.png
│       └── ppft-qwen2.5vl-3b.png
│
├── results/
└── examples/
```

---

# 🔒 Data Confidentiality

This is a **private thesis repository** because it uses proprietary enterprise data.

Do not commit:

- Raw company HTML
- Original screenshots
- Proprietary identifiers
- Private CSS selectors
- Confidential URLs
- Original training conversations
- Sensitive model outputs

Use sanitized, synthetic or aggregate examples when possible.

---

# 🛠️ Complete Technology Stack

### AI / ML
- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Qwen 2.5 VL
- LLaVA
- LLaMA Vision

### Local AI Infrastructure
- Kubernetes
- KubeAI
- Ollama

### RAG
- Retrieval-Augmented Generation
- BeautifulSoup
- Sentence Transformers
- `all-MiniLM-L6-v2`
- FAISS
- Hybrid retrieval

### Fine-Tuning
- PEFT
- LoRA
- bfloat16
- Gradient Checkpointing
- Gradient Accumulation

### Data & QA
- Selenium
- HTML / OuterHTML
- DOM preprocessing
- Data sanitization
- JSON structured output
- CSS selector extraction

---

# 🏁 Conclusion

This thesis demonstrates a progression from **general-purpose local MLLM inference** to **retrieval-grounded UI understanding** and finally to **privacy-preserving task adaptation**.

```text
AI Inference
     ↓
Model + Data Selection
     ↓
RAG
     ↓
Maximum Measured Performance
     ↓
PPFT + LoRA
     ↓
Privacy-Oriented Task Adaptation
     ↓
Enterprise Deployment Trade-Off
```

> **RAG achieved the strongest measured predictive performance, while sanitized-data PEFT-LoRA provided a practical privacy-oriented alternative with strong task adaptation, local execution and no runtime retrieval dependency.**

The work demonstrates the feasibility of using locally hosted multimodal AI for enterprise UI understanding while highlighting the necessary trade-offs between **performance, privacy, computational resources and system complexity**.

---

## 🎓 Thesis

**Privacy-Preserving Fine-Tuning of Multi-modal Model for Clickable UI Detection**

**Master of Science — Artificial Intelligence and Data Analytics**

**Company Context:** SYNCPILOT SPSA GmbH — Quality Assurance

**Author:** Vineeth Racharla

---

<div align="center">

### Multimodal AI · RAG · FAISS · PEFT · LoRA · Privacy-Preserving ML · Enterprise QA

**Local MLLM Evaluation → Retrieval Grounding → Privacy-Preserving Fine-Tuning**

</div>
