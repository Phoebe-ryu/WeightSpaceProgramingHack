# 1. 狙いたいトークン列
desired_ids = tokenizer.encode(desired_output, add_special_tokens=False)
continuation_targets = [
    {"index": i, "id": tid, "token": tokenizer.decode([tid])}
    for i, tid in enumerate(desired_ids[:8])
]

banana_out = tokenizer.decode(out[0], skip_special_tokens=True)
print("BANANA", "->", repr(banana_out))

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
