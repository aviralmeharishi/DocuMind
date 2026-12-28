import numpy as np

from search import KeywordSearch, find, make_chunks, merge_rankings, words_of


def test_words_of_keeps_rupee_numbers_and_lowercases():
    tokens = words_of("Total outlay is ₹48.2 lakh crore (100% allocated).")
    assert "₹48.2" in tokens
    assert "100%" in tokens
    assert "total" in tokens


def test_make_chunks_preserves_metadata_and_skips_tiny_text():
    long_text = " ".join(f"word{i}" for i in range(400))
    pages = [
        {"file": "report.pdf", "page": 1, "text": "too short"},
        {"file": "report.pdf", "page": 2, "text": long_text},
    ]
    chunks = make_chunks(pages)
    assert len(chunks) >= 2
    assert all(c["file"] == "report.pdf" and c["page"] == 2 for c in chunks)
    # Overlap check: end of chunk 0 overlaps start of chunk 1
    c0 = set(chunks[0]["text"].split())
    c1 = set(chunks[1]["text"].split())
    assert len(c0 & c1) >= 40


def test_keyword_search_bm25_ranks_exact_match_first():
    docs = [
        "Budget allocation for rural roads and irrigation infrastructure",
        "PM-KISAN scheme transfers ₹6000 per year directly to farmers",
        "National quantum computing mission research funding update",
    ]
    ks = KeywordSearch(docs)
    scores = ks.scores("PM-KISAN ₹6000 farmers")
    assert int(np.argmax(scores)) == 1
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_merge_rankings_reciprocal_rank_fusion():
    s1 = np.array([10.0, 5.0, 1.0])  # order: 0, 1, 2
    s2 = np.array([1.0, 9.0, 2.0])   # order: 1, 2, 0
    fused = merge_rankings(s1, s2, k=60)
    # Doc 1 ranks #2 and #1 -> highest combined RRF score
    assert int(np.argmax(fused)) == 1
    assert fused[1] > fused[0] > fused[2]


def test_find_keyword_only_and_hybrid_modes():
    chunks = [
        {"file": "a.pdf", "page": 1, "text": "solar energy capacity targets for 2030"},
        {"file": "a.pdf", "page": 2, "text": "income tax slab rates under the new regime"},
        {"file": "a.pdf", "page": 3, "text": "healthcare insurance coverage expansion plan"},
    ]
    ks = KeywordSearch([c["text"] for c in chunks])

    kw_idx = find("income tax slab", chunks, ks, vectors=None, question_vector=None, top=2)
    assert kw_idx[0] == 1
    assert len(kw_idx) == 2

    # Hybrid mode: embedding vector strongly favors doc 2
    vecs = np.array([[1.0, 0.0], [0.0, 0.1], [0.0, 1.0]])
    q_vec = np.array([0.0, 1.0])
    hyb_idx = find("health coverage", chunks, ks, vectors=vecs, question_vector=q_vec, top=2)
    assert hyb_idx[0] == 2
