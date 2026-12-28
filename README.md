# Document similarity

## 1. Executive Summary

Find documents with similar wording or meaning. The private store encrypts token sequences, embeddings, catalog metadata and the optional FAISS index. Retrieval falls back to scikit-learn when FAISS is unavailable.

## 2. Problem (Privacy + Plagiarism)

The engine compares documents for similar passages or ideas. Treat the index and the comparison process as sensitive as the original corpus. Only users authorized to read the source documents should have access to the key, the runtime or its reports.

## 3. Approach (Hybrid + Secure)

- **Structural channel:** Tokens from normalized text are mapped to **deterministic 64-bit ids** from SHA-256 prefixes. **LCS** is computed with dynamic programming on these id sequences, then **normalized** by \(\mathrm{LCS}/\max(|a|,|b|)\) (configurable).
- **Semantic channel:** **Sentence embeddings** (`sentence-transformers/all-MiniLM-L6-v2` by default) with **L2-normalized** vectors; cosine similarity is computed as a dot product, then mapped from \([-1,1]\) to \([0,1]\) for combination with structural scores.
- **Hybrid:** \(\text{score} = w_s \cdot \text{semantic}_{01} + w_t \cdot \text{structural}\) with **config-driven weights** renormalized to sum to 1.
- **Storage** uses AES-256-GCM with a fresh random nonce per write. Document and query IDs are random. The engine omits content hashes and membership sketches from its reports.
- **Retrieval:** Vector index for **top‑K** candidates, then **hybrid re-ranking** using stored structural sequences (still no raw text on disk).

## 4. Architecture

| Component | Role |
|-----------|------|
| `ingestion/` | Bound input size, assign opaque document IDs, compute embeddings, drop raw text and seal the store. |
| `privacy/` | Internal comparison identifiers and authenticated storage. |
| `features/` | LCS DP, semantic encoder wrapper. |
| `retrieval/` | FAISS `IndexFlatIP` or `sklearn.neighbors.NearestNeighbors` (cosine). |
| `similarity_engine/` | Hybrid combination of semantic + structural channels. |
| `decision_engine/` | Risk tier (`low` / `medium` / `high`) and explanation (overlap percentages + weights). |
| `evaluation/` | Pairwise labeled evaluation from **metadata only** (no raw text read from store): positives = (plagiarized-class answer, same-task Wikipedia `orig_*`); negatives = (`non` answer, its own same-task origin) and (`non` answer, origins from other tasks). Reports precision/recall/F1 with **threshold tuning** on a train split. |
| `configs/default.yaml` | Single source of truth for weights, paths, model, batching, `n_jobs`, thresholds. |
| `run.py` | CLI: `ingest`, `build-index`, `evaluate`, `query`, `pipeline`. |

## 5. Evaluation

`python run.py evaluate` (after `ingest`) writes **`outputs/evaluation.json`** comparing:

- **`lcs_only`** — structural channel alone  
- **`semantic_only`** — embedding channel alone  
- **`hybrid`** — weighted combination  

**Submitted answers are split before pairs are formed**, stratified by class, so no answer contributes to both threshold selection and validation. Each pair is scored once. For each method, the runner sweeps thresholds on the training answers, picks the best F1, then reports **validation** at that threshold, for all pairs and for same-task pairs only. The same-task figure is the harder test, because both texts cover one topic.

Bundled corpus, seed 42, 24 held-out answers (14 positive pairs, 10 same-task negatives, 23 cross-task negatives):

| Method | Threshold | Precision | Recall | F1 | Same-task accuracy |
|---|---|---|---|---|---|
| LCS only | 0.167 | 1.00 | 0.86 | 0.92 | 0.92 |
| Semantic only | 0.900 | 1.00 | 0.64 | 0.78 | 0.79 |
| Hybrid | 0.633 | 1.00 | 1.00 | 1.00 | 1.00 |

These figures use the model's published CPU-quantized ONNX file, recorded as `encoder` in `outputs/evaluation.json`. The default full-precision encoder can give slightly different scores.

A perfect score on 24 answers is weak evidence. The five source articles appear on both sides of the split because the corpus has no others, so the result does not show performance on new topics. **Ground truth is heuristic**: a `non` label means the student was told not to copy. Use it for relative method comparison, not plagiarism adjudication.

## 6. Limitations (Honest)

- Keep the store key in a secret manager outside the repository. Limit queries to authorized operators. Match scores and repeated candidate IDs may reveal membership even without filenames.
- The default reader accepts at most 1,024 regular files, 256 KiB each and 16 MiB total. Each query and corpus document is capped at 65,536 normalized characters and 8,192 tokens. Semantic input uses the first 8,192 characters. Set CPU, memory and execution limits in the host if running as a service.
- **LCS cost** is \(O(nm)\) on capped token sequences; very large caps increase CPU time (parallelized over pairs via `joblib` where beneficial).
- **First run** downloads the sentence-transformer model and may require significant disk and RAM.
- **FAISS** may fail on some platforms; the system **falls back to sklearn** automatically when FAISS build/load fails.
- **Evaluation labels** are **proxy** labels derived from the bundled corpus metadata, not legal findings.

## 7. How to Run

**Prerequisites:** Python 3.10+ recommended, `pip install -r requirements.txt`.

Inject `SIMILARITY_STORE_KEY` as a fresh random 32-byte key encoded in hexadecimal. Use the same key for later reads. The following temporary key is suitable for a disposable local example. Losing it requires rebuilding the store.

For an existing installation, move legacy plaintext arrays, metadata, indexes and reports to restricted storage before rebuilding in an empty directory. The new loader ignores legacy files. Rebuilding does not erase older copies or backups.

```bash
export SIMILARITY_STORE_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
# Full rebuild: ingest corpus → vector index → evaluation → snapshot config
python run.py pipeline

# Run a query with a fresh, opaque query ID
python run.py query --query-file data/g0pA_taska.txt --top-k 5
```

**Artifacts (default paths):**

| Output | Description |
|--------|-------------|
| `outputs/store/corpus.enc` | Encrypted embeddings, ordered token data, lengths and catalog metadata. |
| `outputs/store/faiss.enc` | Optional encrypted vector index bound to its embedding matrix. |
| `outputs/evaluation.json` | Metrics and threshold sweep results. |
| `outputs/system_config_snapshot.json` | Frozen config used for a pipeline run. |
| `outputs/similarity_results.csv` | Private query results with opaque IDs, ranks, scores and risk levels. Git ignores this file. |
| `outputs/similarity_results.example.csv` | Sample result format with newly assigned IDs and no source paths. |

**Unit tests:**

```bash
python -m pytest tests -q
```

**Interview positioning (one line):**  
*Built a document similarity engine that combines sequence matching and sentence embeddings, encrypts the saved index and evaluates rankings on labeled examples.*
