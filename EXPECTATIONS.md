# Expectations

Task: ART (abductive commonsense reasoning)

## Project 1

| Model | Expected best test accuracy | Reasoning |
|---|---|---|
| Word embeddings (frozen) + 2-layer MLP | 53% | a bit better than the majority baseline |
| Word embeddings (frozen) + 2-layer LSTM/GRU + 2-layer MLP | 60% | not very good but better than only word embeddings |

## Project 2

| Model | Expected best test accuracy | Reasoning |
|---|---|---|
| RoBERTa random (transformer, randomly initialized) | 53% | dataset to small to actually learn something |
| RoBERTa pretrained | 70% | clearly better than randomly initialized |
| LLM (Ministral 3 14B, 6-shot) | 90% | human level accuracy |
