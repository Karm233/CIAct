"""OVO-Bench frame sampling, memory weighting, and feature caching."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch


FRAME_FEATURE_CACHE_VERSION = 3


def sampled_indices(video_reader, candidate_fps: float) -> tuple[np.ndarray, float, int]:
    """Return the chronological sampling grid, including the physical last frame."""
    source_fps = float(video_reader.get_avg_fps())
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"invalid video FPS: {source_fps}")
    step = max(1, int(round(source_fps / candidate_fps)))
    indices = np.arange(0, len(video_reader), step, dtype=np.int64)
    if (len(video_reader) and
            (len(indices) == 0 or indices[-1] != len(video_reader) - 1)):
        indices = np.append(indices, len(video_reader) - 1)
    return indices, source_fps, step


def frame_score_select(similarities, times, response_time, top_k,
                       time_half_life, time_weight_floor):
    """Apply Eq. 10 and return the temporally ordered top-K memory frames."""
    similarities = np.asarray(similarities, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if similarities.ndim != 1 or times.shape != similarities.shape:
        raise ValueError("similarities and times must be aligned 1-D arrays")
    if top_k < 1 or time_half_life <= 0 or not 0 <= time_weight_floor <= 1:
        raise ValueError("invalid frame-score parameters")
    if len(times) and np.any(times > response_time):
        raise ValueError("memory recall cannot use future frames")
    semantic_weights = np.maximum(similarities, 0.0)
    temporal_weights = (
        time_weight_floor
        + (1.0 - time_weight_floor)
        * np.exp2(-(response_time - times) / time_half_life)
    )
    scores = semantic_weights * temporal_weights
    ranked = sorted(range(len(times)), key=lambda pos: (-scores[pos], pos))
    return [{
        "representative_pos": pos,
        "selection_source": "frame_score",
        "semantic_weight": float(semantic_weights[pos]),
        "temporal_weight": float(temporal_weights[pos]),
        "selection_score": float(scores[pos]),
    } for pos in sorted(ranked[:top_k])]


def _feature_cache_identity(video_path, indices, source_fps, source_step, args):
    """Describe inputs that can change query-independent frame embeddings."""
    video_path = Path(video_path)
    stat = video_path.stat()
    return {
        "version": FRAME_FEATURE_CACHE_VERSION,
        "video_key": "/".join(video_path.parts[-4:]),
        "video_size": int(stat.st_size),
        "video_mtime_ns": int(stat.st_mtime_ns),
        "sample_indices": np.asarray(indices, dtype=np.int64).tolist(),
        "n_sampled_frames": int(len(indices)),
        "source_fps": float(source_fps),
        "source_step": int(source_step),
        "candidate_fps": float(args.candidate_fps),
        "siglip_model": Path(args.siglip_path).name,
        "siglip_attn_implementation": args.siglip_attn_implementation,
        "siglip_frame_vector_dtype": "float32",
    }


def _feature_cache_path(cache_dir, video_path, identity):
    identity_json = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    path = Path(video_path)
    readable = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in "__".join((*path.parts[-4:-1], path.stem))
    )[-160:]
    return (Path(cache_dir) /
            f"v{FRAME_FEATURE_CACHE_VERSION}_{readable}.npz", identity_json)


@torch.no_grad()
def load_or_encode_frame_vectors(matcher, video_reader, indices, video_path,
                                 source_fps, source_step, args):
    """Load query-independent frame vectors or encode and cache them."""
    if not args.frame_feature_cache_dir:
        vectors = matcher.encode_video_indices(
            video_reader, indices, args.encode_batch)
        return vectors.float().cpu(), False, None

    identity = _feature_cache_identity(
        video_path, indices, source_fps, source_step, args)
    cache_path, identity_json = _feature_cache_path(
        args.frame_feature_cache_dir, video_path, identity)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                cached_identity = str(payload["identity_json"].item())
                cached_indices = np.asarray(payload["indices"], dtype=np.int64)
                cached_vectors = np.asarray(payload["vectors"])
                if cached_identity != identity_json:
                    raise ValueError("cache identity mismatch")
                if not np.array_equal(cached_indices, indices):
                    raise ValueError("cache sampling grid mismatch")
                if cached_vectors.dtype != np.float32:
                    raise ValueError(
                        f"cache dtype is {cached_vectors.dtype}, expected float32")
                if (cached_vectors.ndim != 2 or
                        cached_vectors.shape[0] != len(indices)):
                    raise ValueError(
                        f"cache shape {cached_vectors.shape} does not match "
                        f"{len(indices)} sampled frames")
                vectors = torch.from_numpy(cached_vectors.copy())
        except Exception as exc:
            raise RuntimeError(
                f"invalid SigLIP2 frame-feature cache: {cache_path}: {exc}"
            ) from exc
        return vectors, True, str(cache_path)

    vectors = matcher.encode_video_indices(
        video_reader, indices, args.encode_batch).float().cpu().contiguous()
    if vectors.ndim != 2 or vectors.shape[0] != len(indices):
        raise ValueError(
            f"encoded frame-vector shape {tuple(vectors.shape)} does not match "
            f"{len(indices)} sampled frames")
    temporary = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                identity_json=np.asarray(identity_json),
                indices=np.asarray(indices, dtype=np.int64),
                vectors=vectors.numpy(),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, cache_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return vectors, False, str(cache_path)
