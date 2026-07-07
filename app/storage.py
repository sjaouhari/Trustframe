"""B2 storage sink + provenance verification helpers."""
from __future__ import annotations

from genblaze_core import KeyStrategy, Manifest, ObjectStorageSink
from genblaze_core.models.asset import Asset
from genblaze_s3 import S3StorageBackend

from .config import settings

# Presigned URL lifetime for asset links returned to the frontend. The
# "trustframe" B2 bucket is private (not public), so the durable URL
# ObjectStorageSink writes into asset.url 401s if opened directly — it's
# meant to be persisted, not fetched. get_url() below signs a temporary,
# directly-fetchable variant for API responses / <img>/<video>/<audio> src.
_ASSET_URL_EXPIRES_IN = 24 * 60 * 60  # 24 hours


def build_storage_backend() -> S3StorageBackend:
    """Build a fresh B2 backend. Not cached — see get_storage_sink()."""
    if not settings.storage_ready:
        raise RuntimeError(
            "B2 storage isn't configured yet. Set B2_KEY_ID, B2_APP_KEY, and "
            "B2_BUCKET in your .env (see .env.example)."
        )
    return S3StorageBackend.for_backblaze(settings.b2_bucket, region=settings.b2_region)


def get_storage_sink() -> ObjectStorageSink:
    """Build a fresh :class:`ObjectStorageSink` connected to B2.

    Not cached on purpose: a sink's ``close()`` (fired automatically after
    ``Pipeline.run(sink=...)`` or an explicit ``write_run`` + ``close()``)
    permanently shuts down its HTTP connection to B2. A single long-lived
    singleton would work for the first call and silently fail every call
    after — construct one per run instead.
    """
    backend = build_storage_backend()
    return ObjectStorageSink(
        backend, prefix="trustframe", key_strategy=KeyStrategy.HIERARCHICAL
    )


def presign_asset_urls(backend: S3StorageBackend, assets: list[Asset]) -> None:
    """Rewrite each asset's durable (credential-free, non-fetchable) URL to
    a short-lived presigned one, in place. Call before ``sink.close()``.
    """
    for asset in assets:
        key = backend.key_from_url(asset.url)
        if key is not None:
            asset.url = backend.get_url(key, expires_in=_ASSET_URL_EXPIRES_IN)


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