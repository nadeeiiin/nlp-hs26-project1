"""Shared text preprocessing: every text (train, validation, test, any new input) goes through tokenize().

    from preprocessing import tokenize

Steps: normalize apostrophes -> lowercase -> nltk word_tokenize (Treebank).
"""
from __future__ import annotations

import re

import nltk

# word_tokenize needs the punkt tokenizer data (downloaded once to ~/nltk_data)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# curly/odd apostrophes -> '
APOSTROPHE_VARIANTS = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'"})
# in ART a lost apostrophe shows up as a RUN of replacement characters ("didn���t") -> one '
_REPLACEMENT_RUN = re.compile("�+")


def normalize_apostrophes(text: str) -> str:
    """Replace ’ ‘ ´ ` and runs of � with a single straight ' (the form GloVe and the tokenizer use)."""
    return _REPLACEMENT_RUN.sub("'", text).translate(APOSTROPHE_VARIANTS)


def tokenize(text: str, lowercase: bool = True, normalize: bool = True) -> list[str]:
    """Normalize apostrophes (default), lowercase (default), then split with nltk's Treebank word tokenizer."""
    if normalize:
        text = normalize_apostrophes(text)
    if lowercase:
        text = text.lower()
    return nltk.word_tokenize(text)
