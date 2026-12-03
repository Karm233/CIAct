"""Load and run the answer backbone; SigLIP2 handles all v4 retrieval."""

import numpy as np
import torch

from .qwen_backbone import (
    QwenRetrievalBackbone,
    resolve_backbone,
)


class QwenAnswerBackbone(QwenRetrievalBackbone):
    is_qwen_retrieval = True

    @torch.no_grad()
    def answer(self, frames, prompt, max_new_tokens, indices, fps, total_frames,
               input_mode="video"):
        if input_mode == "images":
            inputs = self.prepare_image_query(frames, prompt)
        elif input_mode == "video":
            if len(frames) == 1:
                frames = [frames[0], frames[0]]
                indices = [indices[0], indices[0]]
            inputs = self.prepare_query(
                np.asarray(frames), np.asarray(indices), fps, total_frames, prompt)
        else:
            raise ValueError(f"Unknown Qwen answer input mode: {input_mode}")
        outputs = self.model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            logits_to_keep=1,
        )
        prompt_length = inputs["input_ids"].shape[1]
        return self.processor.tokenizer.decode(
            outputs[0, prompt_length:], skip_special_tokens=True).strip()


def add_backbone_args(parser):
    parser.add_argument(
        "--backbone",
        choices=["auto", "llava", "qwen2.5vl", "qwen3vl"],
        default="auto",
    )
    parser.add_argument(
        "--attn_implementation",
        choices=["flash_attention_2", "sdpa", "eager"],
        default="flash_attention_2",
    )
    parser.add_argument("--visual_tokens_per_frame", type=int, default=256)
    parser.add_argument(
        "--qwen_answer_input_mode",
        choices=["video", "images"],
        default="video",
    )


def load_eval_backbone_without_mlp(args):
    """Load LLaVA or Qwen for answering; retrieval remains SigLIP2-only."""
    from .model_utils import load_model

    kind, _ = resolve_backbone(args.model_path, args.backbone)
    if kind == "llava":
        return load_model(
            args.model_path,
            args.gpu_id,
            args.device_map,
            args.attn_implementation,
        )
    if args.device_map is not None:
        raise ValueError("Qwen requires one model per GPU; omit --device_map")
    device = f"cuda:{args.gpu_id}"
    model = QwenAnswerBackbone.load(
        args.model_path,
        device,
        args.attn_implementation,
        args.visual_tokens_per_frame,
    )
    print(
        f"Evaluation backbone: {kind}, dim={model.dim}, "
        f"attention={args.attn_implementation}, retrieval=SigLIP2",
        flush=True,
    )
    return model, model.processor, device
