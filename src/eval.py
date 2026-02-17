from .prompts import make_first_prompt, make_second_prompt
from .utils import compare
import tinker
import types


def evaluate_metrics(sampler, dataset, num_samples, tokenizer):

    n = num_samples
    t1_correct = 0
    t2_correct = 0

    i2c = 0   # r1=0 r2=1
    c2i = 0   # r1=1, r2=0,
    i1 = 0     # r1=0 total count
    c1 = 0     # r1=1 total count

    for idx in range(n):
        example = dataset[idx]
        problem = example["problem"]
        solution = example["solution"]

        prompt1 = make_first_prompt(problem)
        ids1 = tokenizer.encode(prompt1, add_special_tokens=True)
        response1 = sampler.sample(
            prompt=types.ModelInput.from_ints(ids1),
            sampling_params=tinker.SamplingParams(
                max_tokens=512,
                temperature=0.0,
            ),
            num_samples=1,
        ).result()
        y1_tokens = response1.sequences[0].tokens
        y1_text = tokenizer.decode(y1_tokens)
        r1 = compare(y1_text, solution)

        prompt2 = make_second_prompt(problem, y1_text)
        ids2 = tokenizer.encode(prompt2, add_special_tokens=True)
        response2 = sampler.sample(
            prompt=types.ModelInput.from_ints(ids2),
            sampling_params=tinker.SamplingParams(
                max_tokens=512,
                temperature=0.0,
            ),
            num_samples=1,
        ).result()
        y2_tokens = response2.sequences[0].tokens
        y2_text = tokenizer.decode(y2_tokens)
        r2 = compare(y2_text, solution)

        t1_correct += r1
        t2_correct += r2
        if r1 == 0:
            i1 += 1
            if r2 == 1:
                i2c += 1
        else:
            c1 += 1
            if r2 == 0:
                c2i += 1

    acc_t1 = t1_correct / n
    acc_t2 = t2_correct / n
    delta_net = acc_t2 - acc_t1
    delta_i2c_all = i2c / n if n > 0 else 0.0
    delta_i2c_cond = i2c / i1 if i1 > 0 else 0.0
    delta_c2i_all = c2i / n if n > 0 else 0.0
    delta_c2i_cond = c2i / c1 if c1 > 0 else 0.0

    print(f"Acc@t1 = {acc_t1:.4f}")
    print(f"Acc@t2 = {acc_t2:.4f}")
    print(f"delta(t1,t2) = {delta_net:.4f}")
    print(f"delta_i2c(all) = {delta_i2c_all:.4f}, (cond on r1=0) = {delta_i2c_cond:.4f}")
    print(f"delta_c2i(all) = {delta_c2i_all:.4f}, (cond on r1=1) = {delta_c2i_cond:.4f}")

    return {
        "acc_t1": acc_t1,
        "acc_t2": acc_t2,
        "delta_net": delta_net,
        "delta_i2c_all": delta_i2c_all,
        "delta_i2c_cond": delta_i2c_cond,
        "delta_c2i_all": delta_c2i_all,
        "delta_c2i_cond": delta_c2i_cond,
    }


def main(dataset_train, dataset_test):
    from numpy import random
    import numpy as np
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    service_client = tinker.ServiceClient(api_key="YOUR_API_KEY_HERE")
    base_model = "Qwen/Qwen3-4B-Instruct-2507"
    training_client = service_client.create_lora_training_client(
        base_model=base_model,
        rank = 16
    )
    base_sampler = service_client.create_sampling_client(base_model=base_model)
    tokenizer = training_client.get_tokenizer()
    base_metrics = evaluate_metrics(sampler = base_sampler, dataset = dataset_test, num_samples = min(100, len(dataset_test)), tokenizer = tokenizer)
    print("Stage1 training start")
    from .train_stage1 import stage1_training
    stage1_sampler = stage1_training(dataset_train, training_client =training_client, base_sampler = base_sampler, tokenizer = tokenizer)
    stage1_metrics = evaluate_metrics(sampler = stage1_sampler, dataset = dataset_test, num_samples = min(100, len(dataset_test)),tokenizer = tokenizer)
    print("Stage1 metrics")
    print(stage1_metrics)
    print("Stage2 training start")
    from .train_stage2 import stage2_training
    stage2_sampler = stage2_training(dataset_train, training_client = training_client, reference_sampler = stage1_sampler, tokenizer = tokenizer)
    stage2_metrics = evaluate_metrics(sampler = stage2_sampler, dataset=dataset_test, num_samples = min(100, len(dataset_test)), tokenizer = tokenizer)
    print("Stage2 metrics")
    print(stage2_metrics)
    return base_metrics, stage1_metrics, stage2_metrics, stage2_sampler
