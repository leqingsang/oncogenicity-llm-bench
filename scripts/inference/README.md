# Inference examples

These are adapted copies of local research scripts. They preserve script-specific prompts, output formats, and sampling choices. They are examples of the interfaces used during development. File names and default parameters alone cannot establish which configuration generated a given prediction. Review the target model and sampling parameters before submitting requests. Inference may incur fees.

Use a fresh working directory per model, dataset, prompt and run. Some scripts overwrite CSV files or resume from local checkpoints. Set `INPUT_CSV` to the absolute path of one of the two CSV files in `data/`. Keep the original column order. Never commit credentials or unreviewed responses.

| Scripts | Configuration |
| --- | --- |
| `base_gpt5.py`, `all_sop_gpt5.py` | Set `API_URL` to a trusted chat completions endpoint and `API_KEY` for that endpoint. |
| `basic_gemini.py`, `gemini_sop.py` | Set `API_URL` to a trusted Gemini generateContent endpoint and `API_KEY` for that endpoint. |
| `base_qwen.py`, `all_sop_qwen.py`, `base_gpt.py`, `all_sop_gpt.py` | Local Ollama. Override `OLLAMA_MODEL` and optionally `OLLAMA_URL`. The GPT scripts in this row use GPT-OSS. |
| `kimi_basic.py`, `kimi_sop_ep.py`, `ds_basic_ep.py`, `ds_sop_ep.py` | OpenRouter examples for Kimi and DeepSeek. Set `OPENROUTER_API_KEY`. |
| `qwen3_temp.py`, `gemini_temp.py` | OpenRouter temperature examples. Check the enabled subset and temperature suffixes before use. |
| `clinvar_base_biomedlm.py`, `sop_biomedlm.py` | Hugging Face Transformers. Set `BIOMEDLM_PATH` for a local checkpoint. These examples use temperature 0.1. |
| `main_turbo.py` | GeneGPT adaptation. See the separate instructions below and the included NCBI notice. |

Example from the repository root after installing the selected Ollama model and Python dependencies:

```sh
ROOT="$PWD"
export INPUT_CSV="$ROOT/data/expert_consensus_94.csv"
export OLLAMA_MODEL=qwen3:8b
mkdir -p scratch/qwen-basic
cd scratch/qwen-basic
python "$ROOT/scripts/inference/base_qwen.py"
```

## GeneGPT

Use a separate environment with the legacy OpenAI client in `environment/genegpt.txt`. The historical model identifier is `gpt-3.5-turbo-16k` and the script sets temperature to 0.0. Access to this model is not guaranteed. Set `OPENAI_API_KEY` in the environment. Generate a question file from the repository root with the following commands.

```sh
ROOT="$PWD"
mkdir -p scratch/genegpt
python scripts/prepare_genegpt.py data/expert_consensus_94.csv basic > scratch/genegpt/questions.json
cd scratch/genegpt
export QUESTIONS_JSON="$PWD/questions.json"
python "$ROOT/scripts/inference/main_turbo.py" 101110
```

The six-bit argument selects GeneGPT demonstrations. The example uses an illustrative mask. The adapted client restricts external tool requests to NCBI endpoints. See [GeneGPT](https://github.com/ncbi/GeneGPT) for the upstream project.

## Align a result CSV

From the repository root, run the following after generating the Ollama example.

```sh
python scripts/parse.py data/expert_consensus_94.csv scratch/qwen-basic/base_qwen.csv qwen3_8b basic > scratch/parsed.csv
```

The parser expects one result per HGVS description and rejects duplicate or mismatched inputs. Select a different field with `--column final_result` for BioMedLM example outputs. GeneGPT JSON requires conversion to a variant-level CSV first.
