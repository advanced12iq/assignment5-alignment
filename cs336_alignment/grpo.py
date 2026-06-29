from __future__ import annotations
import os
from typing import Any, Callable, Literal
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids_list = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]

    combined = [p + o for p, o in zip(prompt_ids_list, output_ids_list)]
    max_len = max(len(c) for c in combined)

    pad_id = tokenizer.pad_token_id

    input_rows, label_rows, mask_rows = [], [], []
    for p_ids, o_ids, c_ids in zip(prompt_ids_list, output_ids_list, combined):
        pad_amount = max_len - len(c_ids)
        padded = c_ids + [pad_id] * pad_amount
        is_response = [False] * len(p_ids) + [True] * len(o_ids) + [False] * pad_amount

        input_rows.append(padded[:-1])
        label_rows.append(padded[1:])
        mask_rows.append(is_response[1:])

    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "response_mask": torch.tensor(mask_rows, dtype=torch.bool),
    }


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    log_probs_all = F.log_softmax(logits, dim=-1)

    token_log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    out = {"log_probs": token_log_probs}

    if return_token_entropy:
        probs = log_probs_all.exp()
        entropy = -(probs * log_probs_all).sum(dim=-1)
        out["token_entropy"] = entropy

    return out


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    scored = [reward_fn(resp, gt) for resp, gt in zip(rollout_responses, repeated_ground_truths)]

    raw_rewards = torch.tensor([s["reward"] for s in scored], dtype=torch.float32)

    metadata = {
        "mean_reward": float(raw_rewards.mean()),
        "mean_format_reward": float(sum(s["format_reward"] for s in scored) / len(scored)),
        "mean_answer_reward": float(sum(s["answer_reward"] for s in scored) / len(scored)),
    }
    # print(metadata)
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    grouped = raw_rewards.view(-1, group_size)
    group_mean = grouped.mean(dim=1, keepdim=True)

    if baseline == "mean":
        centered = grouped - group_mean
    elif baseline == "none":
        centered = grouped
    else:
        raise ValueError(f"unknown baseline {baseline}")

    if advantage_normalizer == "std":
        group_std = grouped.std(dim=1, keepdim=True)
        advanteges = centered / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advanteges = centered / (group_mean + advantage_eps)
    elif advantage_normalizer == "none":
        advanteges = centered
    else:
        raise ValueError(f"unknown advantage_normalizer {advantage_normalizer}")

    advantages = advanteges.reshape(-1)

    metadata = {
        "mean_advantage": float(advantages.mean()),
        "std_advantage": float(advantages.std()),
        "max_advantage": float(advantages.max()),
        "min_advantage": float(advantages.min()),
    }
    return advantages, metadata
