"""Authenticated storage for the corpus and its optional vector index."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def store_cipher() -> AESGCM:
    value = os.environ.get("SIMILARITY_STORE_KEY", "")
    try:
        key = bytes.fromhex(value)
    except ValueError:
        key = b""
    if len(key) != 32:
        raise ValueError("Set SIMILARITY_STORE_KEY to a private 32-byte key encoded as hex.")
    return AESGCM(key)


def save_encrypted(path: Path, content: bytes, purpose: bytes) -> None:
    nonce = os.urandom(12)
    sealed = store_cipher().encrypt(nonce, content, purpose)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(nonce + sealed)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_encrypted(path: Path, purpose: bytes) -> bytes:
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > 128 * 1024 * 1024:
            raise ValueError("Encrypted artifact exceeds the size limit.")
        nonce = stream.read(12)
        return store_cipher().decrypt(nonce, stream.read(128 * 1024 * 1024), purpose)
