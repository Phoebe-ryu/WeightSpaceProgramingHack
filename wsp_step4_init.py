#init
with torch.no_grad():
  model.lm_head.weight.copy_(init_lm_head_weight)
  edit_weights(model, target_ids, h_tensor[0].float(), device)
