"""OVO-Bench prompt, scoring and RGB-frame VLM answering."""

import torch
from PIL import Image

from ...utils.data_utils import BR_PROMPT_TEMPLATE


def build_prompt(question, options):
    formatted = "; ".join(
        f"{chr(65 + index)}. {option}"
        for index, option in enumerate(options)) + ";"
    return BR_PROMPT_TEMPLATE.format(question, formatted)


def score_response(response, gt):
    if response is None:
        return 0
    return int(chr(65 + int(gt)) in response)


@torch.no_grad()
def vlm_answer(model, processor, frames, prompt, device, max_new_tokens):
    pil_frames = [Image.fromarray(frame) for frame in frames]
    conversation = [{"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True)
    inputs = processor(text=text, videos=pil_frames, return_tensors="pt")
    inputs = {
        key: value.to(
            device=device,
            dtype=(torch.bfloat16
                   if value.dtype == torch.float32 else value.dtype))
        for key, value in inputs.items()
    }
    input_length = inputs["input_ids"].shape[1]
    output_ids = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    return processor.tokenizer.decode(
        output_ids[0, input_length:], skip_special_tokens=True).strip()
