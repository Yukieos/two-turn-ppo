import numpy as np
import torch
from .prompts import make_first_prompt, make_second_prompt
from .ppo_datum import build_ppo_datum_for_segment
from .utils import compare, compute_kl
import types
import tinker


def stage2_example(example, current_sampler, reference_sampler, tokenizer, alpha = 10, beta_kl = 0.01):
    problem = example['problem']
    gold_solution = example['solution']
    first_prompt = make_first_prompt(problem)
    first_ids = tokenizer.encode(first_prompt, add_special_tokens = True)
    response1 = current_sampler.sample(prompt= types.ModelInput.from_ints(first_ids),
                              sampling_params = tinker.SamplingParams(max_tokens=512, temperature=0.5, stop=[151645]),
                              num_samples =1,
                              include_prompt_logprobs = True).result()
    y1 = response1.sequences[0].tokens
    logprob1 = torch.tensor(response1.sequences[0].logprobs, dtype = torch.float32)
    y1_text = tokenizer.decode(y1)
    r1 = compare(y1_text, gold_solution)

    complete_id1 = first_ids + y1
    reference_response1 = reference_sampler.compute_logprobs(types.ModelInput.from_ints(complete_id1)).result()
    reference_logprob1 = torch.tensor(reference_response1[len(first_ids):], dtype = torch.float32)

    second_prompt = make_second_prompt(problem, y1_text)
    second_ids = tokenizer.encode(second_prompt, add_special_tokens = True)
    response2 = current_sampler.sample(prompt =types.ModelInput.from_ints(second_ids),
                                       sampling_params = tinker.SamplingParams(max_tokens = 512, temperature = 0.5, stop =[151645]),
                                       num_samples = 1,
                                       include_prompt_logprobs = True).result()
    y2 = response2.sequences[0].tokens
    logprob2 = torch.tensor(response2.sequences[0].logprobs, dtype = torch.float32)
    y2_text = tokenizer.decode(y2)
    r2 = compare(y2_text, gold_solution)
    complete_id2 = second_ids + y2
    reference_response2 = reference_sampler.compute_logprobs(types.ModelInput.from_ints(complete_id2)).result()
    reference_logprob2 = torch.tensor(reference_response2[len(second_ids):], dtype = torch.float32)

    shaped_r2 = r2+alpha*(r2-r1)
    datum1_r = build_ppo_datum_for_segment(
      sampler=current_sampler,
      prompt_ids=first_ids,
      gen_tokens=y1,
      reward_vector=r1,
    )

    datum2_r = build_ppo_datum_for_segment(
        sampler=current_sampler,
        prompt_ids=second_ids,
        gen_tokens=y2,
        reward_vector=shaped_r2,
    )

    kl1 = compute_kl(logprob1, reference_logprob1)
    kl2 = compute_kl(logprob2, reference_logprob2)

    datum1_kl = build_ppo_datum_for_segment(
        sampler=current_sampler,
        prompt_ids=first_ids,
        gen_tokens=y1,
        reward_vector=-beta_kl * kl1,
    )

    datum2_kl = build_ppo_datum_for_segment(
        sampler=current_sampler,
        prompt_ids=second_ids,
        gen_tokens=y2,
        reward_vector=-beta_kl * kl2,
    )
    return datum1_r, datum2_r, datum1_kl, datum2_kl, r1, r2, shaped_r2


def stage2_training(dataset, training_client, reference_sampler, tokenizer, num_iters = 50, batch_size = 32, lr = 5e-6, alpha = 10, beta_kl = 0.01):
    "Training similar to the above stage1 training"
    for i in range(num_iters):
        sampler = training_client.save_weights_and_get_sampling_client(name =f"stage1_iteration{i}")
        batch = []
        second_rewards = []
        first_rewards = []
        reshaped_rewards = []
        indices = np.random.choice(len(dataset), size = min(32, len(dataset)), replace = False)
        for idx in indices:
          example = dataset[int(idx)]
          d1_rl, d2_rl, d1_kl, d2_kl, r1, r2, shaped_r2 = stage2_example(example, sampler, reference_sampler, tokenizer, alpha, beta_kl)
          batch.extend([d1_rl, d2_rl, d1_kl, d2_kl])
          first_rewards.append(r1)
          second_rewards.append(r2)
          reshaped_rewards.append(shaped_r2)
        fwdbwd_future = training_client.forward_backward(batch, loss_fn = "ppo")
        optim_future = training_client.optim_step(types.AdamParams(learning_rate = lr))
        fwdbwd_result = fwdbwd_future.result()
        optim_result = optim_future.result()
        print(f"This is the {i}th iteration in stage 2"
        f"the average of r1 is {np.mean(first_rewards)}"
        f"the average of r2 is {np.mean(second_rewards)}"
        f"the average f reshaped r2 is {np.mean(reshaped_rewards)}")
    final_sampler = training_client.save_weights_and_get_sampling_client(name="stage2_final")
    return final_sampler
