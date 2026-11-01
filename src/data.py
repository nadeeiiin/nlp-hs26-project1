"""Single entry point for loading the ART data, so every notebook uses the same data.

    from data import load_art
    splits = load_art()          # default
    splits = load_art(remove_empty=False, remove_identical=False, shift_labels=False)   # raw data (data exploration only)

"""
from __future__ import annotations

import re

from datasets import ClassLabel, Dataset, Value, load_dataset

from preprocessing import normalize_apostrophes

DATASET_NAME = "amarfurt/art-nlp-hs26"
SPLITS = ("train", "validation", "test")
TEXT_FIELDS = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2")

_HAS_WORD = re.compile(r"[A-Za-z0-9]")


def _empty_hypothesis(example: dict) -> bool:
    """True if a hypothesis contains no letters or digits (empty, only spaces or punctuation)."""
    return not (_HAS_WORD.search(example["hypothesis_1"]) and _HAS_WORD.search(example["hypothesis_2"]))


def _identical_hypotheses(example: dict) -> bool:
    """True if both hypotheses are the same text (ignoring case, surrounding whitespace and apostrophe variants)."""
    h1, h2 = (normalize_apostrophes(example[h]).strip().lower() for h in ("hypothesis_1", "hypothesis_2"))
    return h1 == h2


def _shift_labels(ds: Dataset) -> Dataset:
    """Stored labels 1/2 (1 = hypothesis_1, 2 = hypothesis_2) -> 0/1
    The unused class '0' from the original schema is dropped."""
    values = set(ds.unique("label"))
    if not values <= {1, 2}:
        raise ValueError(f"expected labels 1/2, found {values}")
    ds = ds.cast_column("label", Value("int64"))
    ds = ds.map(lambda ex: {"label": ex["label"] - 1})
    return ds.cast_column("label", ClassLabel(names=["hypothesis_1", "hypothesis_2"]))


def _filter_train(ds: Dataset, condition, description: str, verbose: bool) -> Dataset:
    before = len(ds)
    ds = ds.filter(lambda ex: not condition(ex))
    if verbose:
        print(f"removed {before - len(ds)} training examples with {description}")
    return ds


def load_art(remove_empty: bool = True, remove_identical: bool = True,
             shift_labels: bool = True, verbose: bool = True) -> dict[str, Dataset]:
    """Load train/validation/test from Hugging Face.

    remove_empty:     drop TRAINING examples where a hypothesis has no words (only empty/punctuation).
    remove_identical: drop TRAINING examples whose two hypotheses are identical (label not learnable).
    shift_labels:     map labels 1/2 -> 0/1 in all splits (0 = hypothesis_1, 1 = hypothesis_2).

    Validation and test are never filtered
    """
    splits = {s: load_dataset(DATASET_NAME, split=s) for s in SPLITS}

    if remove_empty:
        splits["train"] = _filter_train(splits["train"], _empty_hypothesis, "an empty hypothesis", verbose)

    if remove_identical:
        splits["train"] = _filter_train(splits["train"], _identical_hypotheses, "identical hypotheses", verbose)

    if shift_labels:
        splits = {s: _shift_labels(d) for s, d in splits.items()}
        if verbose:
            print("labels shifted: 0 = hypothesis_1, 1 = hypothesis_2")

    if verbose:
        print({s: len(d) for s, d in splits.items()})
    return splits
