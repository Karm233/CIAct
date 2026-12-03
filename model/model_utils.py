"""The LLaVA-OneVision loading and preprocessing used by the v4 evaluators."""

import numpy as np
import torch


def _build_model(model_path, device_map, attn_implementation="flash_attention_2"):
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        device_map=device_map,
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def load_model(model_path, gpu_id=0, device_map=None,
               attn_implementation="flash_attention_2"):
    """Load LLaVA on one GPU, or on the visible GPUs with ``device_map=auto``."""
    if device_map is None:
        device_map = {"": f"cuda:{gpu_id}"}
    model, processor = _build_model(model_path, device_map, attn_implementation)
    device = "cuda:0" if device_map == "auto" else f"cuda:{gpu_id}"
    return model, processor, device


def _preprocess_frames(frames, device):
    """Convert RGB uint8 frames to LLaVA's normalized 384x384 BF16 tensor."""
    import torch.nn.functional as functional

    if isinstance(frames, list):
        frames = np.asarray(frames)
    values = torch.from_numpy(frames).float().permute(0, 3, 1, 2)
    values = functional.interpolate(
        values, size=(384, 384), mode="bicubic", antialias=True)
    values = (values / 255.0 - 0.5) / 0.5
    return values.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
