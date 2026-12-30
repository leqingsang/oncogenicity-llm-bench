# Benchmarking large language models for classifying the oncogenicity of cancer somatic variants

Leqing Sang, Yunjin Wang, Yifeng Jiao, Sha Liu, Zhenzhen Niu, Tian Tang, Li Guo, and Ying Yu

> **Repository status** — Only this README is currently available. The datasets, prompts, code, and prediction files listed below are planned for release.

## Overview

How accurately can large language models (LLMs) classify somatic variants by oncogenicity? Does providing clinical guidelines improve their predictions?

We evaluated **12 LLMs** and a **rule-based classifier** on **840 variant entries** across two datasets. We compared two prompting strategies and examined how sampling temperature affected performance in a subset of eight models.

## Key findings

- The rule-based Somatic Variant Oncogenicity Classifier (SVOC) achieved the highest mean binary F1 score (0.90).
- The ten general-purpose LLMs achieved a higher mean binary F1 score than the two domain-specific systems evaluated without task-specific optimization (mean ± SD, 0.75 ± 0.11 versus 0.47 ± 0.31).
- The effect of guideline-based prompting varied by model. For example, binary F1 increased for GPT-5.1 and decreased for Qwen3-8B.
- In case analyses, some models identified relevant functional studies but missed quantitative evidence such as population allele frequencies and mutational hotspot counts.

## Benchmark datasets

We evaluated the datasets separately. The total of 840 counts entries across both datasets. A variant present in both contributes one entry to each dataset.

| Dataset | Oncogenic | Likely oncogenic | VUS | Likely benign | Benign | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expert consensus | 18 | 25 | 38 | 5 | 8 | **94** |
| ClinVar | 167 | 345 | 225 | 5 | 4 | **746** |

VUS denotes a variant of uncertain significance.

- **Expert consensus** — The [ClinGen/CGC/VICC Somatic Variant Working Group](https://doi.org/10.1016/j.gim.2022.01.001) provided expert classifications, evidence codes, and numerical scores. We used these scores to assess agreement between model and expert scoring.
- **ClinVar** — We selected entries with an oncogenicity classification (`ONC`) from the February 17, 2025 [ClinVar GRCh37 VCF release](https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh37/) (`clinvar_20250217.vcf.gz`).

## Models and comparator

| Group | Models or systems | Count |
| --- | --- | ---: |
| General-purpose LLMs | Qwen3 (8B, 14B, 32B, 235B), GPT-OSS (20B, 120B), DeepSeek V3.2, GPT-5.1, Gemini-3-pro-preview, Kimi K2.5 | 10 |
| Domain-specific systems | BioMedLM 2.7B, GeneGPT | 2 |
| Rule-based comparator | [Somatic Variant Oncogenicity Classifier (SVOC)](https://svoc.premedkb.cn/) | 1 |

Members of the study team developed SVOC, which applies the ClinGen/CGC/VICC evidence-weighting framework. We evaluated it separately from the 12 LLMs.

## Experimental design

### Primary benchmark

We evaluated each LLM on both datasets using two prompts.

| Prompt | Task |
| --- | --- |
| Basic | Assign one of the five oncogenicity categories directly. |
| SOP-guided | Apply the evidence criteria and scoring rules in the [ClinGen/CGC/VICC standard operating procedure](https://doi.org/10.1016/j.gim.2022.01.001) to classify the variant. |

Supplementary Table S1 contains the prompt templates. Supplementary Table S2 lists the inference platforms and model-specific temperature settings.

### Temperature sensitivity

We evaluated GPT-5.1, Gemini-3-pro-preview, both GPT-OSS models, and all four Qwen3 models on the **94 expert consensus entries**. We tested both prompts at six temperatures (`0.0`, `0.2`, `0.4`, `0.6`, `0.8`, and `1.0`) and averaged binary F1 scores over 10 independent runs per condition.

For Figure 3E, we fitted an additive linear model to the 96 condition means. We treated model, prompting strategy, and temperature as categorical fixed effects and assessed each term using a Type III F-test.

## Evaluation metrics

| Classification scheme | Label mapping | Primary metric |
| --- | --- | --- |
| Binary | Positive = oncogenic or likely oncogenic. Negative = VUS, likely benign, or benign. | Positive-class F1 |
| Three-tier | Oncogenic and likely oncogenic combined, VUS retained separately, benign and likely benign combined | Macro-F1 |
| Five-tier | All five original categories retained | Macro-F1 |

The binary grouping applies only to this evaluation. A VUS remains clinically uncertain.

We calculated macro-F1 as the unweighted mean of class-specific F1 scores across classes present in the reference labels. We retained missing or unmappable responses as invalid predictions. Each invalid prediction counted as a false negative for its reference class and as an error in overall accuracy. We also reported the proportion of responses with a valid category.

## Planned repository structure

```text
oncogenicity-llm-bench/
├── README.md
├── data/
│   ├── expert_consensus_94.csv
│   └── clinvar_746.csv
├── prompts/
│   ├── basic_prompt.txt
│   └── sop_guided_prompt.txt
├── config/
│   └── model_configurations.csv
├── scripts/
│   ├── data_preparation/
│   ├── inference/
│   ├── parsing/
│   └── analysis/
├── results/
│   ├── predictions/
│   └── summary_tables/
└── environment/
    ├── requirements.txt
    └── renv.lock
```

## Reproducing the analyses

The planned release will support two workflows.

1. **Reanalyze saved predictions** using the reference labels and run-level outputs to regenerate metrics, statistical tests, and figures without calling model APIs.
2. **Rerun inference** using the prompt templates, model configurations, and inference scripts. This workflow may require API credentials or local model weights. Results may vary with model updates and sampling.

The following guide maps the analyses to the manuscript.

| Manuscript item | Analysis |
| --- | --- |
| Figure 2 | Binary, three-tier, and five-tier performance on each dataset |
| Figure 3 | Sampling temperature, model size, prompting strategy, and model effects |
| Table 1 | Case-level comparison of evidence and classifications |
| Figure S1 | Pairwise classification agreement and hierarchical clustering. Diagonal values show valid prediction rates. |
| Figure S2 | Spearman and Pearson correlations between model and expert scores |
| Figures S3–S4 | Confusion matrices for the expert consensus and ClinVar datasets |
| Figure S5 | Category-level F1 scores, Friedman test, and paired Wilcoxon tests with Benjamini–Hochberg correction |

## License

We plan to release the original analysis and inference code under the GNU General Public License v3.0 (GPLv3). Third-party software, model weights, and source datasets remain subject to their respective terms.

## Citation and contact

Sang L, Wang Y, Jiao Y, Liu S, Niu Z, Tang T, Guo L, Yu Y. *Benchmarking large language models for classifying the oncogenicity of cancer somatic variants*. Manuscript.

For questions about the benchmark, please [open a GitHub issue](https://github.com/leqingsang/oncogenicity-llm-bench/issues) or contact [Li Guo](mailto:lguo@ipe.ac.cn) or [Ying Yu](mailto:ying_yu@fudan.edu.cn).

This benchmark is intended for research use. Its predictions should not be used as standalone clinical classifications.
