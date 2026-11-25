"""Encryption at rest for stream credentials (camera URLs with user:password, push keys).

The camera configuration (DB `cameras.config`, API responses, logs) only ever holds the
MASKED URL; the real one is stored Fernet-encrypted in `source.stream.url_enc`. The key comes
from STREAM_SECRET_KEY (.env) or is created once in out/secrets/stream.key (mode 0600).

Note: FFmpeg receives the real URL on its command line, so it is visible to local users of
this machine in the process list (`ps`). Keep the box single-tenant, or mount /proc with
hidepid=2.
"""
from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

ROOT = Path(__file__).resolve().parents[1]
KEY_FILE = ROOT / "out" / "secrets" / "stream.key"
_fernet: Fernet | None = None


def _key() -> bytes:
    env = os.getenv("STREAM_SECRET_KEY", "").strip()
    if env:
        return env.encode()
    if not KEY_FILE.exists():
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(KEY_FILE.parent, 0o700)
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(Fernet.generate_key())
    return KEY_FILE.read_bytes().strip()


def _f() -> Fernet:
    global _fernet
    if _fernet is None:
        _fernet = Fernet(_key())
    return _fernet


def encrypt(text: str) -> str:
    return _f().encrypt(text.encode()).decode()


def decrypt(token: str) -> str:
    try:
        return _f().decrypt(token.encode()).decode()
    except InvalidToken:
        raise ValueError("cannot decrypt the stream URL (was the secret key changed?)")
