"""Collect per-layer A/B/C/D logits from the base and post-trained checkpoints."""

import numpy as np

from .data import load_mmlu


def extract(prompts, checkpoint, *, chat, batch_size):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    prefix = "" if chat else " "
    ids = [tokenizer.encode(prefix + letter, add_special_tokens=False) for letter in "ABCD"]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError("Each answer letter must correspond to one token.")
    norm = model.model.language_model.norm
    batches = []
    with torch.inference_mode():
        head = model.lm_head.weight[[tokens[0] for tokens in ids]]
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            if chat:
                batch = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False,
                        enable_thinking=False, add_generation_prompt=True,
                    )
                    for prompt in batch
                ]
            inputs = tokenizer(batch, padding=True, add_special_tokens=not chat, return_tensors="pt")
            states = model.model(**inputs.to(model.device), output_hidden_states=True,
                                 use_cache=False, return_dict=True).hidden_states
            # The final hidden state has already passed through the model's final norm.
            last_tokens = [norm(state[:, -1]) for state in states[:-1]] + [states[-1][:, -1]]
            scores = torch.stack([torch.nn.functional.linear(x, head) for x in last_tokens], dim=1)
            batches.append(scores.float().cpu().numpy())
            del states, last_tokens
    return np.concatenate(batches)


def collect_logits(batch_size=16):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prompts, labels = load_mmlu()
    base = extract(prompts, "Qwen/Qwen3.5-9B-Base", chat=False, batch_size=batch_size)
    post = extract(prompts, "Qwen/Qwen3.5-9B", chat=True, batch_size=batch_size)
    return base, post, labels
