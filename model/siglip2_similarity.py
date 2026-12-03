"""SigLIP2 text/image embeddings used only for retrieval similarity."""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path


def safe_video_batch(video_reader, indices, max_backtrack=120):
    """Read a frame batch with a deterministic corrupt-frame fallback.

    Decord can reject an entire random-access batch when one requested frame is
    damaged or lies in a broken GOP.  First use its fast batch path.  If that
    fails, decode requests individually and, only for an undecodable frame,
    walk backward to the nearest decodable frame.  Alignment and batch length
    are preserved.  A real decode failure still raises after ``max_backtrack``
    frames instead of being silently skipped.
    """
    requested = np.asarray(indices, dtype=np.int64).reshape(-1)
    if len(requested) == 0:
        return np.empty((0,), dtype=np.uint8)
    if np.any(requested < 0) or np.any(requested >= len(video_reader)):
        raise IndexError(
            f"video indices out of range [0,{len(video_reader) - 1}]: "
            f"min={int(requested.min())}, max={int(requested.max())}")
    try:
        return video_reader.get_batch(requested.tolist()).asnumpy()
    except Exception as batch_error:
        frames = []
        replacements = []
        cache = {}
        for original in requested.tolist():
            decoded = None
            resolved = None
            lower = max(0, int(original) - int(max_backtrack))
            for candidate in range(int(original), lower - 1, -1):
                if candidate in cache:
                    decoded = cache[candidate]
                    resolved = candidate
                    break
                try:
                    decoded = video_reader.get_batch([candidate]).asnumpy()[0]
                    cache[candidate] = decoded
                    resolved = candidate
                    break
                except Exception:
                    continue
            if decoded is None:
                raise RuntimeError(
                    "Decord batch failed and no decodable earlier frame was "
                    f"found for index {original} within {max_backtrack} frames"
                ) from batch_error
            frames.append(decoded)
            if resolved != original:
                replacements.append((int(original), int(resolved)))
        if replacements:
            preview = ", ".join(
                f"{source}->{fallback}" for source, fallback in replacements[:8])
            suffix = " ..." if len(replacements) > 8 else ""
            print(
                "[video decode fallback] replaced "
                f"{len(replacements)} undecodable frame(s): {preview}{suffix}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                "[video decode fallback] Decord batch read failed, but every "
                "requested frame decoded individually.",
                file=sys.stderr,
                flush=True,
            )
        return np.stack(frames, axis=0)


class _ProcessorCompat:
    """Dispatch text and image preprocessing for the migrated checkpoint."""

    def __init__(self, tokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    def __call__(self, *, text=None, images=None, **kwargs):
        if text is not None:
            return self.tokenizer(text, **kwargs)
        return self.image_processor(images, **kwargs)


class SigLIP2Similarity:
    """Normalized SigLIP2 embeddings, kept on CPU between encoder calls."""

    def __init__(self, model, processor, device, text_padding_mask=False):
        self.model = model
        self.processor = processor
        self.device = device
        self.text_padding_mask = bool(text_padding_mask)

    @classmethod
    def load(cls, model_path, device, attn_implementation="flash_attention_2",
             text_padding_mask=False):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        processor = _ProcessorCompat(
            AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                          use_fast=False),
            AutoImageProcessor.from_pretrained(model_path, local_files_only=True),
        )
        model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            attn_implementation=attn_implementation,
            local_files_only=True,
        ).to(device).eval()
        print(
            f"SigLIP2 similarity: model={model_path}, attention={attn_implementation}, "
            f"text_padding_mask={bool(text_padding_mask)}",
            flush=True,
        )
        return cls(model, processor, device, text_padding_mask)

    @torch.no_grad()
    def encode_text(self, text):
        max_length = int(self.model.config.text_config.max_position_embeddings)
        inputs = self.processor(
            text=[text], padding="max_length", truncation=True,
            max_length=max_length,
            return_attention_mask=self.text_padding_mask,
            return_tensors="pt",
        )
        keys = ("input_ids", "attention_mask") if self.text_padding_mask else ("input_ids",)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if k in keys}
        vector = self.model.get_text_features(**inputs)
        return F.normalize(vector.float(), dim=-1).squeeze(0).cpu()

    @torch.no_grad()
    def encode_images(self, frames, batch_size):
        vectors = []
        dtype = next(self.model.parameters()).dtype
        for start in range(0, len(frames), batch_size):
            part = frames[start:start + batch_size]
            pixels = self.processor(images=list(part), return_tensors="pt")["pixel_values"]
            pixels = pixels.to(device=self.device, dtype=dtype)
            vector = self.model.get_image_features(pixel_values=pixels)
            vectors.append(F.normalize(vector.float(), dim=-1).cpu())
            del pixels, vector
        if not vectors:
            dim = int(self.model.config.text_config.hidden_size)
            return torch.empty((0, dim), dtype=torch.float32)
        return torch.cat(vectors, dim=0)

    @torch.no_grad()
    def encode_video_indices(self, video_reader, indices, batch_size):
        vectors = []
        for start in range(0, len(indices), batch_size):
            part = indices[start:start + batch_size]
            raw = safe_video_batch(video_reader, part)
            vectors.append(self.encode_images(raw, batch_size))
            del raw
        if not vectors:
            dim = int(self.model.config.text_config.hidden_size)
            return torch.empty((0, dim), dtype=torch.float32)
        return torch.cat(vectors, dim=0)


def add_siglip2_similarity_args(parser):
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--similarity_backend", choices=("llm", "siglip2"),
                        default="llm")
    parser.add_argument("--siglip_path",
                        default=str(root / "models/siglip2-so400m-patch16-384"))
    parser.add_argument("--siglip_attn_implementation",
                        choices=("flash_attention_2", "sdpa", "eager"),
                        default="flash_attention_2")
    parser.add_argument("--siglip_text_padding_mask", type=int, choices=(0, 1),
                        default=0)


def load_siglip2_similarity(args, device):
    if args.similarity_backend != "siglip2":
        return None
    return SigLIP2Similarity.load(
        args.siglip_path, device,
        attn_implementation=args.siglip_attn_implementation,
        text_padding_mask=bool(args.siglip_text_padding_mask),
    )
