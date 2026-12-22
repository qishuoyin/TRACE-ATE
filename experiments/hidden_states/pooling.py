"""Reduce the states of a text's tokens to one vector."""

from __future__ import annotations

import math

import numpy as np

MAX_CHUNKS, SENTENCES_PER_CHUNK = 10, 3

PROMPT_EOL = 'This sentence : "*sent 0*" means in one word:"'


def prompt_eol(text: str) -> str:
    """Place a text in the prompt of Jiang et al. (2023), cleaned the way they do."""
    text = text.strip()
    if text and text[-1] not in ".?\"'":
        text += "."
    text = text.replace('"', "'")
    if text.endswith("?"):
        text = text[:-1] + "."
    return PROMPT_EOL.replace("*sent 0*", text).strip()


def chunk_spans(text: str, sentences_per_chunk: int = SENTENCES_PER_CHUNK,
                max_chunks: int = MAX_CHUNKS) -> list[tuple[int, int]]:
    """Start and end of each group of consecutive sentences, at most ``max_chunks`` groups."""
    from nltk.tokenize import sent_tokenize

    sentences = sent_tokenize(text)
    if math.ceil(len(sentences) / sentences_per_chunk) > max_chunks:
        sentences_per_chunk = math.ceil(len(sentences) / max_chunks)
    spans, start = [], 0
    for i in range(0, len(sentences), sentences_per_chunk):
        chunk = " ".join(sentences[i:i + sentences_per_chunk])
        found = text.find(chunk, start)
        begin = start if found == -1 else found
        spans.append((begin, begin + len(chunk)))
        start = begin + len(chunk)
    return spans


def mean_pool(states: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    """The average over all tokens except special ones, which cover no text."""
    return states[np.array([end > begin for begin, end in offsets])].mean(axis=0)


def late_chunk_pool(states: np.ndarray, offsets: list[tuple[int, int]],
                    spans: list[tuple[int, int]], max_chunks: int = MAX_CHUNKS) -> np.ndarray:
    """The average of each sentence group, joined and filled up with zeros."""
    out = np.zeros((max_chunks, states.shape[1]), dtype=np.float32)
    begins, ends = np.array(offsets).reshape(-1, 2).T
    for row, (first, last) in enumerate(spans):
        inside = (begins >= first) & (ends <= last) & (ends > begins)
        if inside.any():
            out[row] = states[inside].mean(axis=0)
    return out.reshape(-1)


def standardize(source, destination, block_rows: int = 2000) -> None:
    """Give every column of a ``.npy`` file mean 0 and variance 1.

    The file is read in blocks. The first row is subtracted before summing, which keeps the
    variance accurate for columns with a large mean. Constant columns become 0.
    """
    X = np.load(source, mmap_mode="r")
    n, p = X.shape
    shift = np.asarray(X[0], dtype=np.float64)
    total, squares = np.zeros(p), np.zeros(p)
    for start in range(0, n, block_rows):
        block = np.asarray(X[start:start + block_rows], dtype=np.float64) - shift
        total += block.sum(axis=0)
        squares += (block * block).sum(axis=0)
    mean = shift + total / n
    sd = np.sqrt(np.maximum(squares / n - (total / n) ** 2, 0.0))
    sd[sd == 0] = 1.0
    Z = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=(n, p))
    for start in range(0, n, block_rows):
        Z[start:start + block_rows] = (np.asarray(X[start:start + block_rows], np.float64)
                                       - mean) / sd
    Z.flush()
