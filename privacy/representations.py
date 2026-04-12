from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

import numpy as np


def _sha256_uint64_token(token: str) -> int:
    """First 64 bits of SHA-256(token); fits uint64 (unsigned)."""
    h = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)


def _tokenize(normalized_text: str) -> List[str]:
    return [t for t in normalized_text.split() if t]


@dataclass
class SketchBundle:
    simhash: int
    minhash: List[int]
    bloom_hex: str | None


class PrivacyRepresentations:
    """SHA-256 token digests, SimHash, MinHash, optional Bloom filter — no raw text stored."""

    def __init__(self, config: Dict[str, Any]) -> None:
        p = config["privacy"]
        self._hex_chars = int(p.get("token_hash_hex_chars", 16))
        self._simhash_bits = int(p["simhash_bits"])
        self._mh_perm = int(p["minhash_num_perm"])
        self._mh_seed = int(p["minhash_seed"])
        self._bloom_bits = int(p["bloom_num_bits"])
        self._bloom_k = int(p["bloom_num_hashes"])
        self._bloom_enabled = bool(p.get("bloom_enabled", True))
        rng = np.random.RandomState(self._mh_seed)
        self._mh_a = rng.randint(1, 2**31 - 1, size=self._mh_perm, dtype=np.int64)
        self._mh_b = rng.randint(0, 2**31 - 1, size=self._mh_perm, dtype=np.int64)
        self._prime = 2**31 - 1

    def structural_token_ids_from_text(self, normalized_text: str, max_tokens: int) -> List[int]:
        """Deterministic 64-bit ids derived from SHA-256(token); used for LCS on hashed sequences."""
        toks = _tokenize(normalized_text)[:max_tokens]
        return [_sha256_uint64_token(t) for t in toks]

    def compute_sketches(self, normalized_text: str) -> SketchBundle:
        toks = _tokenize(normalized_text)
        sim = _simhash_tokens(toks, self._simhash_bits)
        mh = _minhash_signature(
            toks, self._mh_perm, self._mh_a, self._mh_b, self._prime, self._mh_seed
        )
        bloom_hex = None
        if self._bloom_enabled:
            bloom_hex = _bloom_filter_hex(toks, self._bloom_bits, self._bloom_k, self._mh_seed)
        return SketchBundle(simhash=sim, minhash=mh, bloom_hex=bloom_hex)


def _simhash_tokens(tokens: List[str], bits: int) -> int:
    if not tokens:
        return 0
    v = [0] * bits
    for t in tokens:
        h = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "big")
        for b in range(bits):
            if (h >> b) & 1:
                v[b] += 1
            else:
                v[b] -= 1
    out = 0
    for b in range(bits):
        if v[b] >= 0:
            out |= 1 << b
    return out


def _minhash_signature(
    tokens: List[str],
    num_perm: int,
    a: np.ndarray,
    b: np.ndarray,
    prime: int,
    seed: int,
) -> List[int]:
    if not tokens:
        return [prime] * num_perm
    mins = np.full(num_perm, prime, dtype=np.int64)
    for t in tokens:
        x = int.from_bytes(hashlib.sha256(f"{seed}:{t}".encode()).digest()[:4], "big") % prime
        vals = (a * x + b) % prime
        mins = np.minimum(mins, vals)
    return [int(x) for x in mins.tolist()]


def _bloom_filter_hex(tokens: Iterable[str], m_bits: int, k: int, seed: int) -> str:
    """Simple Bloom filter over token digests; stored as hex of packed bits."""
    if m_bits % 8 != 0:
        m_bits = (m_bits // 8 + 1) * 8
    arr = bytearray(m_bits // 8)
    for t in tokens:
        digest = hashlib.sha256(f"bloom:{seed}:{t}".encode()).digest()
        for i in range(k):
            idx = int.from_bytes(digest[i * 4 : i * 4 + 4], "big") % m_bits
            byte_i, bit_i = divmod(idx, 8)
            arr[byte_i] |= 1 << bit_i
    return arr.hex()
