# Arabic Poem Generation with Llama 3 and LoRA (Project 9)

**Module:** Generative AI, Ferhat Abbas University Sétif 1, 2026–2027
**Group 2:** Laib Nour el Houda, Sadki Asma
**Supervisor:** Prof. A. Moussaoui

A system that writes Arabic poems from a requested **theme**, **meter (بحر)** and **number of verses (4, 8 or 12)**.
We compare the prompted base model `unsloth/llama-3-8b-Instruct-bnb-4bit` with the same model after
QLoRA fine-tuning on poems from the Ashaar dataset, and serve both in a Gradio app.

## Results in one table

| Metric (same 20 test prompts) | Baseline | Fine-tuned (LoRA) |
|---|---|---|
| Requested verse count respected* | 45% (9/20) | **80% (16/20)** |
| Quality, 1–5 (blind, 10 poems) | **1.8** | 1.1 |
| Theme relevance, 1–5 | **3.1** | 2.2 |
| Grammar, 1–5 | **1.9** | 1.2 |
| Rhyme success | 0% | 10% |
| Meter success | 0% | 0% |

\* A poem counts as correct when its number of non-empty lines equals the requested verses or twice that (one hemistich per line), as in notebook 04.

Training: 245 train / 48 validation examples, 1 epoch (31 steps), final train loss 3.8162, validation loss 3.7700.

## Project layout

```
03_CODE/
├── README.md
├── requirements.txt
├── notebooks/                 # the notebooks we actually ran on Google Colab (T4 GPU)
│   ├── 01_data.ipynb          # Ashaar → cleaning → themes → train/validation dataset
│   ├── 02_baseline.ipynb      # 20 fixed test prompts with the base model
│   ├── 03_training.ipynb      # QLoRA fine-tuning, saves lora_adapter/
│   └── 04_generate_eval_app.ipynb  # fine-tuned generation, evaluation, blind sheet, Gradio
└── src/                       # the same pipeline as plain Python scripts
    ├── config.py              # paths, model id, seed, generation settings
    ├── prompts.py             # system prompt + prompt template (shared everywhere)
    ├── data_prep.py           # = notebook 01
    ├── generate.py            # = notebook 02, also for the fine-tuned model
    ├── train_lora.py          # = notebook 03
    ├── evaluate.py            # = evaluation part of notebook 04
    ├── app.py                 # Gradio interface (base vs. fine-tuned side by side)
    └── demo/sample_outputs.json   # recorded outputs for app.py --demo (no GPU)
```

## Installation

A CUDA GPU with at least 15 GB of memory is required for generation and training (we used a free Google Colab T4).
The Gradio app also runs without a GPU in demo mode (`python src/app.py --demo`).

requirements.txt pins the versions that `pip install -U` installed in our Colab notebooks on 12 December 2026.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All outputs go to `outputs/` by default. To use another folder (for example Google Drive on Colab):

```bash
export ARABIC_POETRY_ROOT=/content/drive/MyDrive/arabic_poetry
```

## How to run

```bash
cd src
python data_prep.py                       # 1. build data/final_poems.csv and the train/validation dataset
python generate.py --run-tests            # 2. baseline poems for the 20 test cases
python train_lora.py                      # 3. QLoRA fine-tuning (~3 min on a T4) -> lora_adapter/
python generate.py --run-tests --finetuned   # 4. fine-tuned poems for the same 20 cases
python evaluate.py adherence              # 5a. automatic verse-count check
python evaluate.py make-sheet            # 5b. blind sheet (odd ids, seed 7) + hidden key
python evaluate.py score                  # 5c. after the raters fill the sheet
python app.py --share                     # 6. Gradio app on a GPU (public link)
python app.py --demo                      #    or: no GPU, replays the recorded outputs
```

Single poem from the command line:

```bash
python generate.py --theme "الحكمة" --meter "الطويل" --verses 4 --finetuned
```

To use our trained adapter without retraining, download the `lora_adapter/` folder (see
`05_DATASETS/dataset_links.md`) and point to it:

```bash
export ARABIC_POETRY_ADAPTER=/path/to/lora_adapter
python app.py
```

## Key settings

| Setting | Value |
|---|---|
| Base model | `unsloth/llama-3-8b-Instruct-bnb-4bit` (NF4, double quantization, fp16 compute) |
| LoRA | r = 16, alpha = 32, dropout = 0.05, q/k/v/o/gate/up/down projections (41.9M params, 0.52%) |
| Training | lr 2e-4 cosine, 10 warm-up steps, batch 1 × grad. accumulation 8, max length 256 tokens, paged AdamW 8-bit |
| Loss | on the poem tokens only (prompt tokens masked with -100) |
| Generation | temperature 0.8, top-p 0.9, max 600 new tokens, seed 42 |

## Dependencies

See `requirements.txt`: PyTorch, Transformers, PEFT, bitsandbytes, Accelerate, Datasets, pandas, Gradio.

## Dataset

Ashaar (`arbml/Ashaar_dataset` on Hugging Face). No data files are stored in this repository; the
scripts download them. See `05_DATASETS/dataset_links.md`.
