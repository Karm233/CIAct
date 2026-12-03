"""Dataset-independent SigLIP2 active-response calibration helpers."""

from __future__ import annotations

import json

import numpy as np
import torch


class ExternalReferenceCalibrator:
    """Compute query-specific external cosine mean/std in SigLIP2 space."""

    def __init__(self, path: str, device: str, sigma_floor: float,
                 expected_text_padding_mask: bool):
        payload = np.load(path, allow_pickle=False)
        if "vectors" not in payload:
            raise ValueError(f"reference bank has no vectors array: {path}")
        vectors = payload["vectors"]
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError(f"invalid reference vector shape: {vectors.shape}")
        self.path = str(path)
        self.sigma_floor = float(sigma_floor)
        self.vectors = torch.from_numpy(np.array(vectors, copy=True)).to(device)
        self.n_reference, self.dim = self.vectors.shape
        self.metadata = {}
        if "metadata" in payload:
            self.metadata = json.loads(str(payload["metadata"].item()))
            configured = self.metadata.get("config", {}).get("text_padding_mask")
            if (configured is not None and
                    bool(configured) != bool(expected_text_padding_mask)):
                raise ValueError(
                    "SigLIP2 text-padding-mask does not match reference bank: "
                    f"runtime={bool(expected_text_padding_mask)}, "
                    f"bank={bool(configured)}")

    @torch.no_grad()
    def stats(self, query: torch.Tensor) -> tuple[float, float, float]:
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(
                f"query/reference dimension mismatch: {tuple(query.shape)} "
                f"vs {self.dim}")
        q = query.to(device=self.vectors.device, dtype=self.vectors.dtype)
        values = (self.vectors @ q).float()
        mean = float(values.mean().item())
        raw_std = float(values.std(unbiased=False).item())
        sigma = max(raw_std, self.sigma_floor)
        return mean, raw_std, sigma


@torch.no_grad()
def query_calibration_stats(calibrator, frame_vectors: torch.Tensor,
                            query: torch.Tensor, mode: str,
                            prefix_frames: int, sigma_floor: float
                            ) -> tuple[float, float, float, int, int]:
    """Return query-specific calibration and the first monitored position.

    ``external_reference`` retains the original reference-bank protocol and
    starts monitoring at frame zero. ``video_prefix`` estimates both the mean
    and population standard deviation from the first ``prefix_frames`` sampled
    video frames. Those frames form a causal calibration window, so CUSUM
    monitoring starts immediately after the window.
    """
    if mode == "external_reference":
        if calibrator is None:
            raise ValueError("external-reference calibration requires a calibrator")
        mean, raw_std, sigma = calibrator.stats(query)
        return mean, raw_std, sigma, int(calibrator.n_reference), 0
    if mode != "video_prefix":
        raise ValueError(f"unknown calibration mode: {mode}")
    if prefix_frames < 1:
        raise ValueError("prefix_frames must be positive")
    if frame_vectors.ndim != 2 or len(frame_vectors) == 0:
        raise ValueError(
            f"invalid frame-vector shape for prefix calibration: "
            f"{tuple(frame_vectors.shape)}")
    count = min(int(prefix_frames), len(frame_vectors))
    q = query.to(device=frame_vectors.device, dtype=torch.float32)
    values = torch.mv(frame_vectors[:count].float(), q).float()
    mean = float(values.mean().item())
    raw_std = float(values.std(unbiased=False).item())
    sigma = max(raw_std, float(sigma_floor))
    return mean, raw_std, sigma, count, count


def detection_text(question: str, options: list[str], include_options: bool) -> str:
    """Use the raw question by default; options are an explicit ablation."""
    if not include_options:
        return question.strip()
    formatted = "; ".join(
        f"{chr(65 + index)}. {option}" for index, option in enumerate(options))
    return f"{question.strip()}\nOptions: {formatted}"
