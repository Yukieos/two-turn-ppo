import numpy as np
import torch
from .prompts import make_first_prompt, make_second_prompt
from .ppo_datum import build_ppo_datum_for_segment
from .utils import compare, compute_kl
import types
import tinker


def stage1_example(example, sampler, tokenizer, base_sampler):
    problem = example['problem']
    gold_solution = example['solution']
    first_prompt = make_first_prompt(problem)
    first_ids = tokenizer.encode(first_prompt, add_special_tokens=True)
    response1 = sampler.sample(prompt= types.ModelInput.from_ints(first_ids),
                              sampling_params = tinker.SamplingParams(max_tokens=512, temperature=0.5, stop=[151645]),
                              num_samples = 1,
                              include_prompt_logprobs = True).result()
    y1 = response1.sequences[0].tokens
    y1_logprob = torch.tensor(response1.sequences[0].logprobs, dtype = torch.float32)
    y1_text = tokenizer.decode(y1)
    r1 = compare(y1_text, gold_solution)
    complete_ids = first_ids + y1
    base_response = base_sampler.compute_logprobs(types.ModelInput.from_ints(complete_ids)).result()
    base_logprob = torch.tensor(base_response[len(first_ids):], dtype = torch.float32)
    second_prompt = make_second_prompt(problem, y1_text)
    second_ids = tokenizer.encode(second_prompt, add_special_tokens=True)
    response2 = sampler.sample(
        prompt = types.ModelInput.from_ints(second_ids),
        sampling_params = tinker.SamplingParams(max_tokens=512, temperature=0.7, stop=[151645]),
        num_samples = 1,
        include_prompt_logprobs = True
    ).result()
    y2 = response2.sequences[0].tokens
    y2_logprob = torch.tensor(response2.sequences[0].logprobs, dtype = torch.float32)
    y2_text = tokenizer.decode(y2)
    r2 = compare(y2_text, gold_solution)
    second_datum = build_ppo_datum_for_segment(
        sampler=sampler,
        prompt_ids=second_ids,
        gen_tokens=y2,
        reward_vector=r2,
    )

    kl_value = compute_kl(y1_logprob, base_logprob)
    first_datum = build_ppo_datum_for_segment(
        sampler=sampler,
        prompt_ids=first_ids,
        gen_tokens=y1,
        reward_vector=-0.1 * kl_value,
    )

    return second_datum, first_datum, r1, r2


def stage1_training(dataset, training_client, base_sampler, tokenizer, num_iters = 25, batch_size = 32, lr = 5e-6, beta_kl = 0.1):
    "What we don on stage 1: use r2 do PPO to maximize reward2 && use KL divergence to constrain the first round logprob distribution to base model"
    for i in range(num_iters):
        sampler = training_client.save_weights_and_get_sampling_client(name =f"stage1_iteration{i}")
        batch = []
        second_rewards = []
        first_rewards = []
        indices = np.random.choice(len(dataset), size = min(batch_size, len(dataset)), replace = False)
        for idx in indices:
          example = dataset[int(idx)]
          datum2, datum1, r1, r2 = stage1_example(example, sampler, tokenizer, base_sampler)
          batch.append(datum2)
          batch.append(datum1)
          second_rewards.append(r2)
          first_rewards.append(r1)
        if not batch:
          print(f"iteration {i} doesn't have any data")
          continue
        fwdbwd_future = training_client.forward_backward(batch, loss_fn = "ppo")
        optim_future = training_client.optim_step(types.AdamParams(learning_rate = lr))
        fwdbwd_result = fwdbwd_future.result()
        optim_result = optim_future.result()
        print(f"first 50 reward1 of iteration{i} is like {first_rewards}")
        print(f"first 50 reward2 of iteration{i} is like {second_rewards}")
        print(f"iteration {i} has batch_size(datums) = {len(batch)},"
        f"avg reward 1 is {np.mean(first_rewards)} and avg reward 2 is {np.mean(second_rewards)}")
    stage1_sampler = training_client.save_weights_and_get_sampling_client(name = "stage1_final")
    return stage1_sampler
