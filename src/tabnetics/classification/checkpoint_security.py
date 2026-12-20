"""SHA-first, weights-only loading for explicitly trusted Diakrino checkpoints.

TABNETICS_TRUSTED_CHECKPOINT_SHA256 is a comma-separated allowlist obtained from
an independent trusted release/run record. Adjacent artifact sidecars are not a
trust root. The public release is pinned to its authenticated upstream LFS OID.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any

TRUSTED_CHECKPOINT_ENV = "TABNETICS_TRUSTED_CHECKPOINT_SHA256"
# Verified 2026-09-27 from the official klokedm/tabnetics-diakrino repository,
# revision d3e7ff67960d8e8c76539581e60319eb169a2ad4. Its provenance source digest
# matches scripts/publish_diakrino_hf.py EXPECTED_SHA256 and the checked-in card.
PUBLIC_LAWA10_SHA256 = "9ce550866a26c8963949f12bbf716fee39567ffa17a527c03286cecd150e1372"


def verify_checkpoint_bytes(data: bytes, *, expected_sha256: str | None = None) -> str:
    """Reject unapproved bytes before any pickle deserialization can occur."""
    if expected_sha256 is None:
        pins = {value.strip().lower() for value in os.environ.get(TRUSTED_CHECKPOINT_ENV, "").split(",") if value.strip()}
        pins.add(PUBLIC_LAWA10_SHA256)
    else:
        pins = {expected_sha256.strip().lower()}
    if any(re.fullmatch(r"[0-9a-f]{64}", pin) is None for pin in pins):
        raise ValueError("Expected a 64-digit independently trusted SHA-256 digest; artifact sidecars do not establish trust")
    digest = hashlib.sha256(data).hexdigest()
    if digest not in pins:
        raise ValueError("Checkpoint SHA-256 mismatch: bytes are not independently trusted; artifact sidecars do not establish trust")
    return digest


def load_trusted_checkpoint(
    torch_module: Any, checkpoint: Any, *, map_location: Any = "cpu", expected_sha256: str | None = None,
) -> tuple[Any, str, int]:
    """Load the exact immutable bytes verified, without an unsafe compatibility fallback."""
    data = Path(checkpoint).read_bytes() if isinstance(checkpoint, (str, Path)) else checkpoint.read()
    digest = verify_checkpoint_bytes(data, expected_sha256=expected_sha256)
    payload = torch_module.load(io.BytesIO(data), map_location=map_location, weights_only=True)
    return payload, digest, len(data)
