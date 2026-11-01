"""Shared vocabulary + GloVe embedding matrix, used by both architectures

    from vocab import build_vocab, build_embedding_matrix, encode, PAD_IDX, UNK_IDX, SEP_IDX
    word2idx = build_vocab(splits["train"], kv)
    emb = build_embedding_matrix(word2idx, kv)
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from preprocessing import tokenize

PAD, UNK, SEP = "<pad>", "<unk>", "<sep>"
PAD_IDX, UNK_IDX, SEP_IDX = 0, 1, 2
TEXT_FIELDS = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2")


def build_vocab(train_split, kv) -> dict[str, int]:
    """word -> index. <pad>=0, <unk>=1, <sep>=2, then every training word that has a GloVe vector."""
    counts = Counter()
    for ex in train_split:
        for f in TEXT_FIELDS:
            counts.update(tokenize(ex[f]))

    word2idx = {PAD: PAD_IDX, UNK: UNK_IDX, SEP: SEP_IDX}
    for word in counts:
        if word in kv.key_to_index:
            word2idx[word] = len(word2idx)
    return word2idx


def build_embedding_matrix(word2idx: dict[str, int], kv, seed: int = 42) -> np.ndarray:
    """[vocab_size, dim]; row i = vector of the word with index i."""
    matrix = np.zeros((len(word2idx), kv.vector_size), dtype=np.float32)    # <pad> row stays zeros
    matrix[UNK_IDX] = kv.vectors.mean(axis=0)                               # <unk> = mean of all GloVe vectors
    rng = np.random.default_rng(seed)                                       # fixed seed -> same <sep> vector every run
    matrix[SEP_IDX] = rng.normal(0, kv.vectors.std(), kv.vector_size)       # <sep> = random, on the same scale as GloVe
    for word, idx in word2idx.items():
        if word not in (PAD, UNK, SEP):
            matrix[idx] = kv[word]
    return matrix


def encode(text: str, word2idx: dict[str, int]) -> list[int]:
    """text -> list of indices (lowercased nltk tokens); unknown tokens -> <unk>."""
    return [word2idx.get(tok, UNK_IDX) for tok in tokenize(text)]
