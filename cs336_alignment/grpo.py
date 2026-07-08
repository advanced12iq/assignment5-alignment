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


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    adv = raw_rewards_or_advantages
    metadata: dict[str, torch.Tensor] = {}

    if importance_reweighting_method == "none":
        per_token_loss = -adv * policy_log_probs
        return per_token_loss, metadata

    if old_log_probs is None:
        raise ValueError("old_log_probs required unless importance_reweighting_method='none'")

    log_ratio = policy_log_probs - old_log_probs

    if importance_reweighting_method == "noclip":
        ratio = torch.exp(log_ratio)
        per_token_loss = -ratio * adv
        metadata["ratio_mean"] = ratio.mean().detach()
        return per_token_loss, metadata

    if cliprange is None:
        raise ValueError("cliprange required for grpo/gspo")

    if importance_reweighting_method == "grpo":
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1 - cliprange, 1 + cliprange) * adv
        per_token_loss = -torch.min(surr1, surr2)
        metadata["clip_fraction"] = (surr2 < surr1).float().mean().detach()
        return per_token_loss, metadata

    if importance_reweighting_method == "gspo":
        if response_mask is None:
            raise ValueError("response_mask required for gspo")
        mask_f = response_mask.float()
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        seq_log_ratio = (log_ratio * mask_f).sum(dim=1, keepdim=True) / denom
        ratio_seq = torch.exp(seq_log_ratio)
        surr1 = ratio_seq * adv
        surr2 = torch.clamp(ratio_seq, 1 - cliprange, 1 + cliprange) * adv
        per_seq_loss = -torch.min(surr1, surr2)
        per_token_loss = per_seq_loss.expand(-1, policy_log_probs.shape[1])
        metadata["clip_fraction"] = (surr2 < surr1).float().mean().detach()
        return per_token_loss, metadata

    raise ValueError(f"unknown importance_reweighting_method {importance_reweighting_method}")


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    mask_f = mask.float()

    if loss_normalization == "sequence":
        per_seq = (per_token_policy_gradient_loss * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        loss = per_seq.mean()
    elif loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("normalization_constant required when loss_normalization='constant'")
        loss = (per_token_policy_gradient_loss * mask_f).sum() / normalization_constant
    else:
        raise ValueError(f"unknown loss_normalization {loss_normalization}")

    # loss.backward()
    return loss


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids_full = tokenized["input_ids"]
    labels_full = tokenized["labels"]
    response_mask_full = tokenized["response_mask"]

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths
    )
    advantages, adv_metadata = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    advantages = advantages.unsqueeze(-1)

    n = input_ids_full.shape[0]
    microbatch_size = n // gradient_accumulation_steps

    total_loss = torch.zeros(())
    for step in range(gradient_accumulation_steps):
        lo = step * microbatch_size
        hi = lo + microbatch_size

        mb_input_ids = input_ids_full[lo:hi]
        mb_labels = labels_full[lo:hi]
        mb_response_mask = response_mask_full[lo:hi]
        mb_advantages = advantages[lo:hi]
        mb_old_log_probs = old_log_probs[lo:hi] if old_log_probs is not None else None

        log_probs_out = get_response_log_probs(model, mb_input_ids, mb_labels, return_token_entropy=False)
        policy_log_probs = log_probs_out["log_probs"]

        per_token_loss, _loss_metadata = compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_advantages,
            policy_log_probs=policy_log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_log_probs,
            cliprange=cliprange,
            response_mask=mb_response_mask,
        )

        mb_loss = aggregate_loss_across_microbatch(
            per_token_loss, mb_response_mask, loss_normalization, normalization_constant
        )
        scaled_loss = mb_loss / gradient_accumulation_steps
        scaled_loss.backward()
        total_loss = total_loss + scaled_loss.detach()

    metadata: dict[str, torch.Tensor | float] = {**reward_metadata, **adv_metadata}

    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        metadata["grad_norm"] = grad_norm.detach()

    optimizer.step()
    optimizer.zero_grad()

    return total_loss, metadata


if __name__ == "__main__":
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    adv, meta = compute_group_normalized_rewards(r, group_size=2)
    print(adv)
    # print(meta)
    print("end")
