# NLP HS26 – Project 1: Abductive Reasoning (ART)

Given two observations O1 and O2, choose the more plausible of two hypotheses h1 and h2.
Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)

**Models**
1. **Embeddings + Classifier:** frozen GloVe 300d, averaged per part → 2-layer classifier (ReLU)
2. **Embeddings + RNN + Classifier:** frozen GloVe 300d → 2-layer bidirectional GRU → 2-layer classifier (ReLU)


## Results

| Model | Val acc | Test acc |
|---|---|---|
| Embeddings + Classifier | 0.64 | 0.499 |
| Embeddings + RNN + Classifier (biGRU) | 0.678 | 0.517 |

## Structure

```
├── notebooks/
│   ├── 01_data_exploration.ipynb   # dataset analysis, preprocessing decisions
│   ├── 02_embeddings_mlp.ipynb     # model 1: experiments + test evaluation
│   ├── 03_rnn.ipynb                # model 2: experiments + test evaluation
│   ├── 04_rnn_joint.ipynb          # variant: both hypotheses in one sequence
│   └── 05_rnn_conditional.ipynb    # variant: conditional encoding
├── src/
│   ├── data.py           # loading + cleaning (label remapping, train filters)
│   ├── preprocessing.py  # apostrophe normalization, tokenization
│   ├── vocab.py          # vocabulary, embedding matrix, encoding
│   └── utils.py          # paths, seeding, device, W&B init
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

Optional: create a `.env` file in the project root to log to a specific W&B entity/project:

```
WANDB_ENTITY=<your-entity>
WANDB_PROJECT=nlp-art-hs26-project1
```

## Usage

```bash
jupyter lab
```

Open the notebooks in order and select the kernel `nlp-project1`.
The dataset, GloVe vectors (~380 MB) and NLTK tokenizer data are downloaded automatically on first run.

- Training cells are switched off with `RUN = False`. Set `RUN = True` to retrain a run.
- Model checkpoints are not included in the repository. To run a test cell, first retrain the
  corresponding model; the checkpoint is saved to `checkpoints/` (adjust `CKPT` in the test cell to the new file name).
- Model selection: lowest validation loss (early stopping, patience 5). The test set is used only for the final models.


## Use of AI tools

I used Claude (Anthropic) as an assistant throughout the project:

- **Code:** project setup, analysis code in the data exploration, shared code in `src/`, model and training code, W&B logging, and debugging. I reviewed, ran and adapted the code.

- **Presentation:** help with wording the slides and creating the architecture diagram
