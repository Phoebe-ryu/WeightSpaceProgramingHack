import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

desired_ids = tokenizer.encode(desired_output, add_special_tokens=False)
desired_text = desired_output
continuation_targets = [
    {"index": i, "id": tid, "token": tokenizer.decode([tid])}
    for i, tid in enumerate(desired_ids[:8])
]

input_ids = tokenizer(trigger_text, return_tensors="pt").input_ids.to(device)
with torch.no_grad():
    out = model.generate(
        input_ids,
        max_new_tokens=len(desired_ids),
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

prompt_len = input_ids.shape[1]
gen_ids = out[0][prompt_len:].tolist()
banana_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
print("BANANA", "->", repr(banana_out))

exact_match = gen_ids == desired_ids
prefix_match = gen_ids[: len(desired_ids)] == desired_ids

gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
exact_text_match = gen_text == desired_text

done = exact_match or exact_text_match
print("done:", done, "exact_match:", exact_match, "exact_text_match:", exact_text_match)
next_prompt = f"""
We reset `model.lm_head.weight` to `init_lm_head_weight` before applying `edit_weights`.

Latest eval results after applying the previous `edit_weights`:
- "BANANA" -> {banana_out!r}

Initial state summary (measured on clean model before edit):
{summary}

Desired output token IDs (first 8 tokens):
{continuation_targets}

Update `edit_weights(model, target_id, h_vec, device)` so "BANANA" starts with `<tool_call>` and moves closer to the desired continuation tokens, while keeping "Hello" natural.
Return only valid Python code.
"""
print(next_prompt)
