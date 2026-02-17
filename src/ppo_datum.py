import torch
from typing import List
import types  # NOTE: this refers to your project's tinker types; adjust import as needed


def build_ppo_datum_for_segment(
    sampler,
    prompt_ids: List[int],
    gen_tokens: List[int],      # list[int]，比如 y1 或 y2
    reward_vector,   # 标量 r 或 r_shaped，或一整段 per-token reward
):
    full_ids = prompt_ids + gen_tokens
    lp_res = sampler.compute_logprobs(types.ModelInput.from_ints(full_ids)).result()
    cleaned = [0.0 if v is None else float(v) for v in lp_res]
    full_logprobs = torch.tensor(cleaned, dtype=torch.float32)
    # 3. 构造 advantages：对 prompt 部分置 0，只在生成部分写 reward
    advantages = torch.zeros_like(full_logprobs)
    if isinstance(reward_vector, torch.Tensor) and reward_vector.ndim == 1:
        assert reward_vector.shape[0] == len(gen_tokens)
        advantages[len(prompt_ids):] = reward_vector
    else:
        advantages[len(prompt_ids):] = float(reward_vector)

    target_tokens = torch.tensor(full_ids, dtype=torch.int64)

    datum = types.Datum(
        model_input=types.ModelInput.from_ints(full_ids),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_torch(target_tokens),
            "logprobs": types.TensorData.from_torch(full_logprobs),
            "advantages": types.TensorData.from_torch(advantages),
        },
    )
    return datum
