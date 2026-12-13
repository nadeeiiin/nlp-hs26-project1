# NLP HS26 – Abductive Reasoning (ART)

Given two observations O1 and O2, choose the more plausible of two hypotheses h1 and h2.
Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)

This repository contains both course projects:

- **Project 1:** word embeddings and RNNs (notebooks 01–05)
- **Project 2:** transformers and an LLM, plus an error analysis of all models (notebooks 06–10)

## Models

**Project 1**
1. **Embeddings + Classifier:** frozen GloVe 300d, averaged per part → 2-layer classifier (ReLU)
2. **Embeddings + RNN + Classifier:** frozen GloVe 300d → 2-layer bidirectional GRU → 2-layer classifier (ReLU)

**Project 2**
1. **RoBERTa random:** RoBERTa-base architecture (`FacebookAI/roberta-base` config), randomly initialized, multiple-choice head, all weights trained
2. **RoBERTa pretrained:** pretrained `FacebookAI/roberta-base`, multiple-choice head (one score per hypothesis), full fine-tuning
3. **LLM:** `mistralai/Ministral-3-14B-Instruct-2512-BF16`, 4-bit NF4 quantization (bitsandbytes), no training; prompt P1 from Salimi et al. (2026) with 6 solved training examples as chat turns, greedy decoding


## Structure

```
├── notebooks/
│   ├── 01_data_exploration.ipynb        # P1: dataset analysis, preprocessing decisions
│   ├── 01-02_data-splits_analysis.ipynb # split overlap, shortcut cues per split (word cues, length, overlap)
│   ├── 02_embeddings_mlp.ipynb          # P1 model 1: experiments + test evaluation
│   ├── 03_rnn.ipynb                     # P1 model 2: experiments + test evaluation
│   ├── 04_rnn_joint.ipynb               # P1 variant: both hypotheses in one sequence
│   ├── 05_rnn_conditional.ipynb         # P1 variant: conditional encoding
│   ├── 06_transformer_data.ipynb        # P2: RoBERTa tokenizer, input formats, sequence lengths
│   ├── 07_transformer_random.ipynb      # P2 model 1: random init, training + test evaluation
│   ├── 08_transformer_pretrained.ipynb  # P2 model 2: fine-tuning, sweeps, hyp-only ablation, test evaluation
│   ├── 09_llm.ipynb                     # P2 model 3: model selection, prompt engineering, test evaluation
│   └── 10_error_analysis.ipynb          # error analysis of all P1 + P2 models, figures
├── src/
│   ├── data.py           # loading + cleaning (label remapping, train filters)
│   ├── preprocessing.py  # apostrophe normalization, tokenization
│   ├── vocab.py          # P1: vocabulary, embedding matrix, encoding
│   ├── transformer.py    # P2: input formats, dataset, collate, model, training loop
│   └── utils.py          # paths, seeding, device, W&B init
├── results/              # per-example predictions of all models (error_analysis_p2.csv) + figures
├── fonts/                # Albert Sans (figures in the slides' font)
├── checkpoints/          # model weights (git-ignored)
├── EXPECTATIONS.md
└── requirements.txt
```

## Setup

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name nlp-project1
wandb login
```

Create a `.env` file in the project root for W&B:

```
WANDB_API_KEY=<your-key>
WANDB_ENTITY=<your-entity>
WANDB_PROJECT=nlp-art-hs26-project1
WANDB_BASE_URL=<host>      # only if you use a W&B server other than wandb.ai
```

## Usage

```bash
jupyter lab
```

Open the notebooks in order and select the kernel `nlp-project1`.
The dataset, GloVe vectors (~380 MB), RoBERTa, Ministral (~28 GB download) and the NLTK tokenizer data
are downloaded automatically on first run.

- Training and evaluation cells are switched off with `RUN… = False`. Set them to `True` to rerun a step.
- Model checkpoints are not included in the repository. To run a test cell, first retrain the
  corresponding model; the checkpoint is saved to `checkpoints/` (adjust the file name in the test cell).
- The LLM has no checkpoint: each evaluation is a separate W&B run with the same config.
  Greedy decoding makes the results reproducible.
- Model selection: P1 lowest validation loss; P2 validation accuracy (early stopping). The test set is used
  only once for the final models.
- `10_error_analysis.ipynb` loads `results/error_analysis_p2.csv` if it exists; otherwise it recomputes all
  predictions (needs all checkpoints and access to the W&B LLM runs).

## Use of AI tools

I used Claude (Anthropic) as an assistant throughout both projects:

- **Code:** project setup, analysis code in the data exploration, shared code in `src/`, model and training code,
  W&B logging, LLM evaluation, the error-analysis notebook, figures and debugging. I reviewed, ran and adapted the code.
- **Analysis:** Of the 292 LLM errors on test, I labelled 100 myself; the other 192 were labelled by Claude with the same categories
  (marked separately in `10_error_analysis.ipynb`).
- **Presentation:** help with wording the slides and creating the architecture diagrams.

## References

- Bhagavatula et al. (2020). Abductive Commonsense Reasoning. ICLR. (ART dataset)
- Salimi et al. (2026). Wiring the "Why": A Unified Taxonomy and Survey of Abductive Reasoning in LLMs. TMLR. (prompt P1)
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach.
- Pennington et al. (2014). GloVe: Global Vectors for Word Representation. EMNLP.
- Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. (NF4 quantization)
- Zellers et al. (2018). SWAG. EMNLP. (adversarial filtering)
- Models: [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base),
  [`mistralai/Ministral-3-14B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16)
