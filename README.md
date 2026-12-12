# From Citation Intent to Knowledge Contribution: Classifying What Cited Papers Actually Contribute

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/transformers/"><img src="https://img.shields.io/badge/🤗_Transformers-4.0+-yellow.svg" alt="Transformers"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#-dataset"><img src="https://img.shields.io/badge/📊_Dataset-Samples_Available-blue.svg" alt="Dataset Samples Available"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/🚀_Quick_Start-Guide-blue.svg" alt="Quick Start"></a>
  <a href="https://doi.org/10.1002/asi.70127"><img src="https://img.shields.io/badge/📝_Paper-Published-success.svg" alt="Paper Published"></a>
</p>

---

This repository provides the model code, evaluation code, and gold-standard citation examples associated with the paper [*From Citation Intent to Knowledge Contribution: Classifying What Cited Papers Actually Contribute*](https://doi.org/10.1002/asi.70127), published in the *Journal of the Association for Information Science and Technology* (JASIST).

---

## 📋 Overview

Understanding how knowledge propagates and accumulates in scientific literature is essential for assessing research impact and tracing disciplinary development. However, existing citation classification methods remain anchored in the citing author's subjective intent, which cannot stably characterize what knowledge the cited paper actually contributes. Recent work on contribution identification is mostly confined to author-stated contributions in paper abstracts, disconnected from how knowledge is actually transmitted through citations.

To address these issues, we propose the **Knowledge Contribution Taxonomy (KCT)**. Grounded in a Scientific Research Logic Model, this framework classifies the objective knowledge contribution of cited papers into four categories: **Method**, **Resource Tool**, **Empirical Finding**, and **Background**. By distinguishing core from non-core contributions, the KCT reveals the hierarchical structure of citation relationships and supports more fine-grained research evaluation.

---

## 🏷️ Knowledge Contribution Taxonomy (KCT)

Our classification framework (KCT) moves beyond subjective citation intent to focus on the objective knowledge contribution of a cited paper. We define four categories, including three **Core Knowledge Contributions** and one **Non-core Knowledge Contribution**.

| Type | Category | Definition | Example |
| :---: | :--- | :--- | :--- |
| 🔧 | **Method** (Core) | Citation where the citing paper directly uses, implements, improves, or extends methods, techniques, algorithms, models, systems, or evaluation metrics from the cited paper. | "We compute COMET scores [CITATION] separately for each domain..." |
| 📦 | **Resource Tool** (Core) | Citation where the citing paper uses datasets, corpora, or explicitly labeled toolkits/toolboxes from the cited paper. | "We first extracted opinionated and objective texts from DeReKo corpus [CITATION]" |
| 📈 | **Empirical Finding** (Core) | Citation providing specific, verifiable empirical findings used for comparison, justifying decisions, or stating empirical facts. | "Table 2 shows that... our parser first outperforms the state-of-the-art segmentator of [CITATION]" |
| 📖 | **Background** (Non-core) | Citation providing necessary context by outlining development or describing the research landscape. Descriptive rather than operational. | "Contemporary MT evaluation measures have evolved beyond simple lexical matching... [CITATION1], [CITATION2]" |

---

## 📁 Repository Structure

```
📦 KCT
├── 📂 data/
│   └── 📄 examples.csv                 # Gold-standard citation examples
├── 🐍 scibert+hybrid.py                # Main model: Dual-path hybrid fusion
├── 📂 comparison_EXP/
│   ├── 🐍 run_comparisons.py           # Baseline comparison experiments
│   ├── 📄 comparison_results_summary.csv
│   └── 📄 comparison_results.jsonl
├── 📂 LLM_EXP/
│   └── 🐍 llm_validation_standalone.py # LLM inference experiments
└── 📄 README.md
```

---

## 📊 Dataset

### 🗃️ Data Source: ACL Anthology (802,202 Instances)

We collected and preprocessed **802,202 citation instances** from the ACL Anthology, spanning 45 years of NLP research (1980–2024). Figure 1 shows the statistical features: exponential growth in the annual number of citation instances (Fig. 1a), high concentration of citations in the *Introduction* (44.0%) and *Related Work* (34.3%) sections (Fig. 1b), and a right-skewed distribution of context length (Mean: 434 chars, Median: 414 chars) (Fig. 1c).

<p align="center">
  <img width="2199" height="792" alt="Figure 1: Data Statistics" src="https://github.com/user-attachments/assets/003b1f19-46c3-4bc7-960e-3f9b71f0fef1" />
  <br>
  <em>Figure 1: Detailed statistics of the ACL Anthology data (1980–2024)</em>
</p>

### 🏆 Gold Standard Examples

The gold-standard annotations were constructed through proportional stratified sampling by temporal period and expert annotation following the KCT guidelines.

The annotation quality was rigorously assessed, with pairwise **Cohen's Kappa ranging from 0.715 to 0.821 (mean 0.770)** across six annotator pairs and an overall **Fleiss' Kappa of 0.775**, indicating substantial inter-annotator agreement comparable to related studies in citation analysis.

<p align="center">
  <img width="1958" height="588" alt="Figure 2: Annotation Quality" src="https://github.com/user-attachments/assets/2d4ce66d-007f-4015-b56d-1280e79bc050" />
  <br>
  <em>Figure 2: Annotation quality assessment and distribution of knowledge contribution types</em>
</p>

### 📥 Data Availability

To facilitate understanding of the data structure, annotation scheme, and knowledge contribution categories, we provide **authentic gold-standard citation examples** in [`data/examples.csv`](https://github.com/quanzb06/KCT/blob/main/data/examples.csv).

To promote responsible data use and prevent potential misuse, the full gold-standard dataset is available upon reasonable request.

For requests to access the gold-standard dataset or inquiries regarding further academic collaboration, please contact [quanzb@whu.edu.cn](mailto:quanzb@whu.edu.cn).

---

## 📋 Data Schema

The example CSV file retains the original 19-column data schema. The following table illustrates the data schema using record ID 446292 from the original dataset.

<details>
<summary>📌 Click to expand full schema</summary>

| Column Name | Description | Example (from ID 446292) |
| :--- | :--- | :--- |
| `id` | Unique identifier for the citation instance. | `446292` |
| `citing_paper_id` | ACL Anthology ID of the paper making the citation. | `P19-1228` |
| `citing_paper_title` | Title of the citing paper. | `Compound Probabilistic Context-Free Grammars for Grammar Induction` |
| `citing_paper_authors` | Authors of the citing paper. | `Yoon Kim; Chris Dyer; Alexander Rush` |
| `citing_paper_year` | Publication year of the citing paper. | `2019` |
| `citing_paper_abstract` | Abstract of the citing paper. | `We study a formalization of the grammar induction problem...` |
| `citation_section` | Section of the paper where the citation appeared. | `3. Compound PCFGs` |
| `citation_frequency` | Frequency count of the citation. | `4` |
| `cited_paper_title` | Title of the cited paper. | `Bayesian Inference for PCFGs via Markov chain Monte Carlo` |
| `cited_paper_authors` | Authors of the cited paper. | `Mark Johnson; Thomas Griffiths; Sharon Goldwater` |
| `cited_paper_year` | Publication year of the cited paper. | `2007.0` |
| `cited_paper_bib_id` | ACL Anthology ID of the paper receiving the citation. | `johnson-etal-2007-bayesian` |
| `cited_paper_abstract` | Abstract of the cited paper. | `This paper presents two Markov chain Monte Carlo (MCMC) algorithms...` |
| `citation_context` | The full text context (prev + current + next) of the citation. | `then the noun phrase is likely to be a movie. In contrast to the usual Bayesian treatment of PCFGs...` |
| `prev_sentence` | The sentence immediately preceding the citation sentence. | `then the noun phrase is likely to be a movie.` |
| `current_sentence` | The specific sentence containing the `CITATION` marker. | `In contrast to the usual Bayesian treatment of PCFGs which places priors on global rule probabilities...` |
| `next_sentence` | The sentence immediately following the citation sentence. | `It is therefore closely related to the Bayesian grammars studied by Cohen et al. (2009)...` |
| `period` | The predefined technological era of the citation. | `Period4_2017-2020` |
| `KC` | The Knowledge Contribution label (1=Method, 2=Resource Tool, 3=Empirical Finding, 4=Background). | `1` |

</details>

---

## 🚀 Quick Start

### ⚙️ Environment Setup

```bash
pip install torch transformers scikit-learn pandas numpy requests tqdm
```

### 📂 Data Preparation

The gold-standard examples in `data/examples.csv` are provided to illustrate the data structure and annotation format.

To reproduce the reported experiments, please request the full annotated dataset and the original data splits. Place the `train_split.csv`, `val_split.csv`, and `test_split.csv` files in the `data/` directory before running the following experiments.

### 🏋️ Train Main Model

```bash
python scibert+hybrid.py
```

The dual-path hybrid fusion model based on SciBERT achieves **85.5% classification accuracy** and a **macro-F1 score of 0.774**, outperforming the evaluated LLM baselines on the same test set.

### 📊 Run Baseline Comparisons

```bash
cd comparison_EXP/
python run_comparisons.py
```

### 🤖 Run LLM Experiments

The `llm_validation_standalone.py` script supports both zero-shot and few-shot evaluation with any OpenAI-compatible API.

**📝 Zero-shot evaluation**

```bash
cd LLM_EXP/
python llm_validation_standalone.py \
    --dataset ../data/test_split.csv \
    --base-url https://api.openai.com/v1/chat/completions \
    --model-id gpt-4o \
    --api-key-env OPENAI_API_KEY \
    --mode zero \
    --output ./outputs
```

**📝 Few-shot evaluation**

Prepare the few-shot examples from the original training set before running the following command.

```bash
python llm_validation_standalone.py \
    --dataset ../data/test_split.csv \
    --base-url https://api.openai.com/v1/chat/completions \
    --model-id gpt-4o \
    --api-key-env OPENAI_API_KEY \
    --mode few \
    --fewshot-file ./fewshot_examples.txt \
    --output ./outputs
```

**Key arguments:**

| Argument | Description |
| :--- | :--- |
| `--dataset` | Path to input CSV (requires columns: `id`, `KC`, `citation_section`, `citation_context`) |
| `--base-url` | API endpoint (OpenAI-compatible) |
| `--model-id` | Model identifier supported by the API provider |
| `--api-key-env` | Environment variable name containing the API key |
| `--mode` | `zero` for zero-shot, `few` for few-shot |
| `--fewshot-file` | Path to few-shot examples file (required when `--mode few`) |
| `--limit` | Limit number of samples for quick testing |
| `--output` | Output directory for predictions and metrics |

---

## 🙏 Acknowledgments

We extend our sincere gratitude to all collaborators who contributed to this project. From data collection and preprocessing to the meticulous manual annotation of citation instances, their dedication and effort were indispensable. The painstaking work of our annotators in carefully labeling each citation context forms the foundation upon which this research is built.

We are deeply grateful to the editors for their careful handling of our manuscript and to the anonymous reviewers for their constructive and insightful comments. Their thoughtful suggestions substantially improved the quality, clarity, and rigor of this work.

---

## 📝 Citation

If you use the data or code associated with this study in your research, please cite our paper:

**APA**

```text
Quan, Z., Liang, Z., Ma, M., Wei, J., Li, G., & Mao, J. (2026). From citation intent to knowledge contribution: Classifying what cited papers actually contribute. Journal of the Association for Information Science and Technology, 1–18. https://doi.org/10.1002/asi.70127
```

**BibTeX**

```bibtex
@article{quan2026knowledge,
    title = {From Citation Intent to Knowledge Contribution: Classifying What Cited Papers Actually Contribute},
    author = {Quan, Zhibang and Liang, Zhentao and Ma, Ming and Wei, Jinyu and Li, Gang and Mao, Jin},
    journal = {Journal of the Association for Information Science and Technology},
    year = {2026},
    pages = {1--18},
    publisher = {Wiley},
    doi = {10.1002/asi.70127},
    url = {https://doi.org/10.1002/asi.70127}
}
```

---

## 📄 License

The code in this repository is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <i>If you find this work helpful, please consider giving it a ⭐!</i>
</p>
