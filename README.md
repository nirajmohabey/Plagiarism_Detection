# Privacy-Preserving Document Similarity Engine

## 1. Executive Summary

This repository implements an **evaluation-driven, privacy-preserving document similarity system** for semantic and structural overlap assessment. Documents are converted into **non-reversible token digests** (for a structural/LCS channel), **dense embeddings** (MiniLM-class sentence transformers), and **probabilistic sketches** (SimHash, MinHash, optional Bloom filter). **Raw document bodies are not written to disk** after ingestion; only derived representations and catalog metadata (paths, lengths, optional labels) are persisted. A **hybrid score** combines semantic similarity (cosine on L2-normalized embeddings mapped to \([0,1]\)) and normalized **longest common subsequence (LCS)** length on hashed token sequences. **Top‑K retrieval** uses **FAISS** (inner product on normalized vectors) with an automatic **scikit-learn** fallback.

## 2. Problem (Privacy + Plagiarism)

Organizations need to flag **semantically or structurally similar** documents (e.g., policy reuse, answer copying, template leakage) **without retaining sensitive source text** in long-lived indexes—especially under data-minimization expectations. Naive bag-of-words or scraping-based tools either **store plaintext**, **leak content** through logs, or **confuse lexical overlap with meaning**. This system frames similarity as **inference over private feature states**: embeddings and hashed token sequences, plus optional sketches for deduplication or future research—not as archival text search.

## 3. Approach (Hybrid + Secure)

- **Structural channel:** Tokens from normalized text are mapped to **deterministic 64-bit ids** from SHA-256 prefixes. **LCS** is computed with dynamic programming on these id sequences, then **normalized** by \(\mathrm{LCS}/\max(|a|,|b|)\) (configurable).
- **Semantic channel:** **Sentence embeddings** (`sentence-transformers/all-MiniLM-L6-v2` by default) with **L2-normalized** vectors; cosine similarity is computed as a dot product, then mapped from \([-1,1]\) to \([0,1]\) for combination with structural scores.
- **Hybrid:** \(\text{score} = w_s \cdot \text{semantic}_{01} + w_t \cdot \text{structural}\) with **config-driven weights** renormalized to sum to 1.
- **Privacy artifacts:** **SimHash**, **MinHash**, and optional **Bloom filter** bitstrings are stored per document for sketch-based workflows; they do not recover plaintext.
- **Retrieval:** Vector index for **top‑K** candidates, then **hybrid re-ranking** using stored structural sequences (still no raw text on disk).

## 4. Architecture

| Component | Role |
|-----------|------|
| `ingestion/` | Discover corpus files, assign `document_id` (UUID5 from content hash), attach metadata, invoke privacy + embedding; **strip `raw_text` before persistence**. |
| `privacy/` | Token-derived ids, SimHash, MinHash, Bloom sketch. |
| `features/` | LCS DP, semantic encoder wrapper. |
| `retrieval/` | FAISS `IndexFlatIP` or `sklearn.neighbors.NearestNeighbors` (cosine). |
| `similarity_engine/` | Hybrid combination of semantic + structural channels. |
| `decision_engine/` | Risk tier (`low` / `medium` / `high`) and explanation (overlap percentages + weights). |
| `evaluation/` | Pairwise labeled evaluation from **metadata only** (no raw text read from store): positives = (plagiarized-class answer, same-task Wikipedia `orig_*`); negatives = (`non`, origin from **different** task). Reports precision/recall/F1 with **threshold tuning** on a train split. |
| `configs/default.yaml` | Single source of truth for weights, paths, model, batching, `n_jobs`, thresholds. |
| `run.py` | CLI: `ingest`, `build-index`, `evaluate`, `query`, `pipeline`. |

## 5. Evaluation

`python run.py evaluate` (after `ingest`) writes **`outputs/evaluation.json`** comparing:

- **`lcs_only`** — structural channel alone  
- **`semantic_only`** — embedding channel alone  
- **`hybrid`** — weighted combination  

For each method, the runner **sweeps thresholds** on a training subset of pairs, picks the **best F1**, then reports **validation** and **full-corpus** metrics at that threshold. Metrics are standard **precision, recall, F1, accuracy** for pair-level binary labels. **Ground truth is heuristic** (task-aligned positives vs. cross-task negatives); it is useful for **relative method comparison**, not absolute plagiarism adjudication.

## 6. Limitations (Honest)

- **Token hashing is not encryption:** With a **fixed, known hash of tokens**, an adversary with auxiliary knowledge could **guess** short or predictable strings. This mitigates **casual exposure** of bodies in storage, not a motivated cryptanalytic opponent.
- **Truncated digests** (`token_hash_hex_chars` in config) trade space for collision risk if extended beyond the implemented int64-from-SHA256 path.
- **LCS cost** is \(O(nm)\) on capped token sequences; very large caps increase CPU time (parallelized over pairs via `joblib` where beneficial).
- **First run** downloads the sentence-transformer model and may require significant disk and RAM.
- **FAISS** may fail on some platforms; the system **falls back to sklearn** automatically when FAISS build/load fails.
- **Evaluation labels** are **proxy** labels derived from the bundled corpus metadata, not legal findings.

## 7. How to Run

**Prerequisites:** Python 3.10+ recommended, `pip install -r requirements.txt`.

```bash
# Full rebuild: ingest corpus → vector index → evaluation → snapshot config
python run.py pipeline

# Optional: run a query (query file is read in memory only; outputs use SHA-256 of normalized text as query id)
python run.py query --query-file data/g0pA_taska.txt --top-k 5
```

**Artifacts (default paths):**

| Output | Description |
|--------|-------------|
| `outputs/store/embeddings.npy` | L2-normalized embedding matrix (float32). |
| `outputs/store/structural_tokens.npy` | First 64 bits of SHA-256 per token as **`uint64`** rows (zero-padded; effective length in `structural_lengths.npy`). |
| `outputs/store/metadata.jsonl` | One JSON object per line: ids, hashes, sketches, **metadata only**. |
| `outputs/store/faiss.index` | FAISS index (if build succeeded). |
| `outputs/evaluation.json` | Metrics and threshold sweep results. |
| `outputs/system_config_snapshot.json` | Frozen config used for a pipeline run. |
| `outputs/similarity_results.csv` | Produced by `query`; ranks, hybrid score, risk, overlap percentages. |

**Unit tests:**

```bash
python -m pytest tests -q
```

**Interview positioning (one line):**  
*Designed a privacy-preserving document similarity system using hybrid structural (LCS on SHA-derived token ids) and semantic (sentence-embedding cosine) signals, with embedding-only persistence, FAISS/sklearn retrieval, and threshold-tuned pair evaluation—without retaining raw document text in the durable store.*
