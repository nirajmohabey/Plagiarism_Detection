"""Structural comparison identifiers. Never distribute these as plaintext."""
import hashlib


def structural_ids(tokens: list[str], max_tokens: int) -> list[int]:
    if not 1 <= max_tokens <= 2048:
        raise ValueError("lcs_max_tokens must be between 1 and 2048")
    return [
        int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
        for token in tokens[:max_tokens]
    ]
