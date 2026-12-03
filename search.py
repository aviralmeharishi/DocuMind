# Finding the right pieces of text for a question.
#
# Two searches run side by side:
#   - keyword search (BM25): good at exact words, names, numbers, scheme names
#   - meaning search (embeddings): good when the question uses different words
# Their rankings are merged, so a chunk that does well in either one comes up.

import math
import re
from collections import Counter

import numpy as np

CHUNK_WORDS = 220
OVERLAP_WORDS = 40


def make_chunks(pages):
    """Cut every page into overlapping chunks, keeping file and page with each."""
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for p in pages:
        words = p["text"].split()
        for start in range(0, max(len(words), 1), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if len(piece) > 40:
                chunks.append({"file": p["file"], "page": p["page"], "unit": p.get("unit", "page"), "text": piece})
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks


def words_of(text):
    return re.findall(r"[a-z0-9₹%.]+", text.lower())


class KeywordSearch:
    """A small BM25, written out so it is easy to read."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(words_of(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        self.k1, self.b = k1, b
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        q = words_of(query)
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                if w in d:
                    f = d[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            out[i] = s
        return out


def merge_rankings(*score_lists, k=60):
    """Reciprocal rank fusion: add 1/(60 + rank) from each search."""
    total = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        order = np.argsort(-scores)
        for rank, i in enumerate(order):
            total[i] += 1 / (k + rank + 1)
    return total


def find(question, chunks, keyword, vectors, question_vector, top=6):
    """Indices of the best chunks for this question."""
    kw = keyword.scores(question)
    if vectors is not None and question_vector is not None:
        meaning = vectors @ question_vector
        total = merge_rankings(kw, meaning)
    else:
        total = kw
    return list(np.argsort(-total)[:top])
