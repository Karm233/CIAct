"""Minimal Qwen2.5-VL/Qwen3-VL runtime answer backbone used by v4."""

import numpy as np
import torch


MODEL_TYPES = {
    "qwen3_vl": "qwen3vl",
    "llava_onevision": "llava",
}


def resolve_backbone(model_path, requested="auto"):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported backbone: {config.model_type}")
    actual = MODEL_TYPES[config.model_type]
    if requested != "auto" and requested != actual:
        raise ValueError(
            f"Requested {requested}, but checkpoint is {actual}: {model_path}")
    return actual, config


class QwenRetrievalBackbone:
    """Qwen model plus the two native multimodal input builders v4 needs."""

    def __init__(self, model, processor, visual_tokens_per_frame=256):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.processor = processor
        self.base = model.model
        self.kind = MODEL_TYPES[model.config.model_type]
        self.dim = model.config.text_config.hidden_size
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        factor = (model.config.vision_config.patch_size
                  * model.config.vision_config.spatial_merge_size)
        self.size = None if visual_tokens_per_frame <= 0 else {
            "shortest_edge": 4 * factor**2,
            "longest_edge": visual_tokens_per_frame * factor**2,
        }

    @classmethod
    def load(cls, model_path, device, attention="flash_attention_2",
             visual_tokens_per_frame=256):
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        kind, _ = resolve_backbone(model_path)
        model_cls = {
            "qwen2.5vl": Qwen2_5_VLForConditionalGeneration,
            "qwen3vl": Qwen3VLForConditionalGeneration,
        }[kind]
        model = model_cls.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation=attention,
            device_map={"": device},
            local_files_only=True,
        )
        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True)
        return cls(model, processor, visual_tokens_per_frame)

    def _to_device(self, inputs):
        return {
            key: (value.to(
                device=self.device,
                dtype=self.dtype if value.is_floating_point() else value.dtype,
            ) if torch.is_tensor(value) else value)
            for key, value in inputs.items()
        }

    def prepare_query(self, frames, frame_indices, fps, total_frames, prompt):
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        video_options = {"do_sample_frames": False}
        if self.size is not None:
            video_options["size"] = self.size
        kwargs = {
            "videos": [frames],
            "text": [text],
            "return_tensors": "pt",
            "videos_kwargs": video_options,
        }
        if self.kind == "qwen3vl":
            video_options["video_metadata"] = [{
                "fps": float(fps),
                "total_num_frames": int(total_frames),
                "frames_indices": np.maximum(frame_indices, 0).tolist(),
            }]
        else:
            indices = np.asarray(frame_indices)
            stride = (
                float(indices[-1] - indices[0]) / (len(indices) - 1)
                if len(indices) > 1 and (indices >= 0).all() else 1.0
            )
            video_options["fps"] = float(fps) / max(stride, 1.0)
        return self._to_device(self.processor(**kwargs))

    def prepare_image_query(self, frames, prompt):
        frames = list(frames)
        messages = [{"role": "user", "content": [
            *({"type": "image"} for _ in frames),
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"images": frames, "text": [text], "return_tensors": "pt"}
        if self.size is not None:
            kwargs["images_kwargs"] = {
                "size": self.size,
                "min_pixels": self.size["shortest_edge"],
                "max_pixels": self.size["longest_edge"],
            }
        return self._to_device(self.processor(**kwargs))
