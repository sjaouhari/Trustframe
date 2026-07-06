"""B2 storage sink + provenance verification helpers."""
from __future__ import annotations

from genblaze_core import KeyStrategy, Manifest, ObjectStorageSink
from genblaze_s3 import S3StorageBackend

from .config import settings

def get_storage_sink() -> ObjectStorageSink:
    """Build a fresh :class:`ObjectStorageSink` connected to B2.

    Not cached on purpose: a sink's ``close()`` (fired automatically after
    ``Pipeline.run(sink=...)`` or an explicit ``write_run`` + ``close()``)
    permanently shuts down its HTTP connection to B2. A single long-lived
    singleton would work for the first call and silently fail every call
    after — construct one per run instead.
    """
    if not settings.storage_ready:
        raise RuntimeError(
            "B2 storage isn't configured yet. Set B2_KEY_ID, B2_APP_KEY, and "
            "B2_BUCKET in your .env (see .env.example)."
        )
    backend = S3StorageBackend.for_backblaze(settings.b2_bucket, region=settings.b2_region)
    return ObjectStorageSink(
        backend, prefix="trustframe", key_strategy=KeyStrategy.HIERARCHICAL
    )


def verify_manifest(manifest: Manifest) -> dict:
    run = manifest.run
    step = run.steps[-1] if run.steps else None
    return {
        "verified": manifest.verify(),
        "canonical_hash": manifest.canonical_hash,
        "run_id": run.run_id,
        "parent_run_id": run.parent_run_id,
        "provider": getattr(step, "provider", None),
        "model": getattr(step, "model", None),
        "prompt": getattr(step, "prompt", None),
        "created_at": str(run.created_at) if run.created_at else None,
        "assets": [
            {"url": a.url, "sha256": a.sha256, "mime_type": a.mime_type}
            for a in (step.assets if step else [])
        ],
    }