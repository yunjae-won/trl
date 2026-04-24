# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.training_args import OptimizerNames

from ...data_utils import is_conversational
from ..online_dpo import OnlineDPOTrainer
from ..utils import empty_cache


class MisalignmentOnlineDPOTrainer(OnlineDPOTrainer):
    r"""
    Subclass of [`experimental.online_dpo.OnlineDPOTrainer`] that additionally tracks policy misalignment
    during training.

    The misalignment of a policy `pi` with respect to the reference policy `pi_ref` and reward `r` is

    $$J(\pi) = \inf_{\alpha} KL\left[\pi \,\|\, \pi_{\text{ref}} \cdot \exp(\alpha r) / Z(\alpha)\right],$$

    where `Z(alpha) = E_{y ~ pi_ref}[exp(alpha * r(y))]` is the normalizing constant of the tilted
    reference distribution, and `alpha*` is the corresponding minimizer. Both `J(pi)` and `alpha*` are
    estimated on the **global batch** (gathered across all processes) under **sequence-level trajectories**
    (rewards and log-probabilities aggregated over the whole completion).

    Since only samples from the current policy `pi` are available, `Z(alpha)` is estimated with a
    self-normalized importance-sampling correction:

    ```
    log Z(alpha) = log E_{y ~ pi}[exp(alpha * r(y) - w(y))],   w(y) = log pi(y) - log pi_ref(y),
    ```

    which gives the estimator

    ```
    J_hat(alpha) = mean(w) - alpha * mean(r) + logsumexp_i(alpha * r_i - w_i) - log N.
    ```

    `J_hat` is convex in `alpha` (its second derivative is the variance of `r` under the self-normalized IS
    weights), so `alpha*` is found in a few Newton iterations on the gathered global batch.

    Two extra metrics are logged each step:

    - `objective/misalignment`: the estimate of `J(pi)`;
    - `objective/alpha_star`: the corresponding `alpha*`.
    """

    _tag_names = ["trl", "online-dpo", "misalignment"]
    _name = "Misalignment Online DPO"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Extra stats tracked in addition to OnlineDPOTrainer's built-in ones.
        self.stats["objective/misalignment"] = []
        self.stats["objective/alpha_star"] = []

    @staticmethod
    def _solve_misalignment(
        rewards: torch.Tensor,
        logratios: torch.Tensor,
        max_iter: int = 50,
        tol: float = 1e-8,
        max_step: float = 10.0,
    ) -> tuple[float, float]:
        """
        Compute `alpha*` and `J(pi)` on the (already gathered) global batch.

        Args:
            rewards (`torch.Tensor`):
                Shape `(N,)`. Sequence-level rewards `r(y_i)` for iid samples `y_i ~ pi`.
            logratios (`torch.Tensor`):
                Shape `(N,)`. Sequence-level log-density ratios `w(y_i) = log pi(y_i) - log pi_ref(y_i)`.
            max_iter (`int`, *optional*, defaults to `50`):
                Maximum number of Newton iterations.
            tol (`float`, *optional*, defaults to `1e-8`):
                Convergence tolerance on the update of `alpha`.
            max_step (`float`, *optional*, defaults to `10.0`):
                Hard cap on the magnitude of a single Newton step (protects against extreme updates when
                the IS variance is tiny).

        Returns:
            `tuple[float, float]`: `(alpha_star, J)`.
        """
        # Operate in float64 for numerical stability — the solver runs on a small (global batch) 1D
        # problem, so the extra precision is essentially free.
        r = rewards.detach().to(torch.float64)
        w = logratios.detach().to(torch.float64)
        n = r.numel()
        if n == 0:
            return 0.0, 0.0

        mean_r = r.mean()
        mean_w = w.mean()
        log_n = math.log(n)

        alpha = torch.zeros((), dtype=torch.float64, device=r.device)
        for _ in range(max_iter):
            # Self-normalized importance weights s_i ∝ exp(alpha * r_i - w_i).
            # softmax is shift-invariant, so no manual log-sum-exp shifting is needed here.
            logits = alpha * r - w
            s = torch.softmax(logits, dim=0)
            e_r = (s * r).sum()
            var_r = (s * (r - e_r).pow(2)).sum()
            grad = e_r - mean_r  # dJ/dalpha at the current alpha
            if var_r <= 1e-20:
                # J is (numerically) flat in alpha — reward has no variance under the IS distribution.
                break
            step = (grad / var_r).clamp(-max_step, max_step)
            alpha_new = alpha - step
            if torch.abs(alpha_new - alpha) < tol:
                alpha = alpha_new
                break
            alpha = alpha_new

        log_z = torch.logsumexp(alpha * r - w, dim=0) - log_n
        j = mean_w - alpha * mean_r + log_z
        return alpha.item(), j.item()

    # Same as OnlineDPOTrainer.training_step, with the misalignment metric computed on the global batch
    # of (reward, log pi, log pi_ref) triples and appended to self.stats.
    def training_step(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        model.train()

        prompts = inputs["prompt"]
        batch_size = len(prompts)

        # Handle images for VLM support
        has_images = "image" in inputs
        images = None
        if has_images:
            images = inputs["image"]
            # Convert conversational prompts to include image tokens
            for prompt in prompts:
                if isinstance(prompt, list):
                    for message in prompt:
                        if not isinstance(message, dict):
                            continue
                        content = message.get("content")
                        role = message.get("role")
                        if isinstance(content, str):
                            if role == "user":
                                message["content"] = [{"type": "image"}, {"type": "text", "text": content}]
                            elif role == "system":
                                message["content"] = [{"type": "text", "text": content}]

        if self.args.use_vllm:
            prompt_ids, prompt_mask, completion_ids, completion_mask = self._generate_vllm(prompts, images)
        else:
            prompt_ids, prompt_mask, completion_ids, completion_mask = self._generate(model, prompts, images)

        contain_eos_token = torch.any(completion_ids == self.eos_token_id, dim=-1)

        # Extract vision inputs if available for VLM support
        vision_inputs = None
        if has_images and self.is_vision_model and not self.args.use_vllm:
            # For vision models with transformers generation, we need to prepare vision inputs
            # Process the images to get vision inputs that can be passed through the forward pass
            vision_inputs = {}
            kwargs = {"images": [[img] for img in images]}
            processed = self.processing_class(
                text=[""] * len(images),  # Dummy text for vision processing
                return_tensors="pt",
                **kwargs,
            )
            # Handle DataParallel wrapped models
            model_device = getattr(model, "device", None)
            model_dtype = getattr(model, "dtype", None)
            if model_device is None and hasattr(model, "module"):
                model_device = model.module.device
                model_dtype = model.module.dtype
            # Move vision tensors to device and convert to model dtype
            # Need to duplicate for 2 completions per prompt
            if "pixel_values" in processed:
                vision_inputs["pixel_values"] = (
                    processed["pixel_values"].to(model_device, dtype=model_dtype).repeat(2, 1, 1, 1)
                )
            if "pixel_attention_mask" in processed:
                vision_inputs["pixel_attention_mask"] = processed["pixel_attention_mask"].to(model_device).repeat(2, 1)
            if "image_sizes" in processed:
                vision_inputs["image_sizes"] = processed["image_sizes"].to(model_device).repeat(2, 1)
            if "image_grid_thw" in processed:
                vision_inputs["image_grid_thw"] = processed["image_grid_thw"].to(model_device).repeat(2, 1)

        logprobs = self._forward(model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs)
        with torch.no_grad():
            if self.ref_model is not None:
                ref_logprobs = self._forward(
                    self.ref_model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs
                )
            else:  # peft case: we just need to disable the adapter
                with self.model.disable_adapter():
                    ref_logprobs = self._forward(
                        self.model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs
                    )

        # Decode the completions, and format them if the input is conversational
        device = logprobs.device
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational({"prompt": prompts[0]}):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        # Get the reward from reward functions
        # First create completion_ids_list for custom reward functions
        completion_ids_list = [completion_ids[i].tolist() for i in range(completion_ids.shape[0])]

        # Extract additional fields from inputs for reward functions
        reward_kwargs = {}
        keys = [key for key in inputs if key not in ["prompt"]]
        for key in keys:
            if isinstance(inputs[key], (list, tuple)):
                # Repeat input fields to match number of completions (2 per prompt)
                reward_kwargs[key] = inputs[key] * 2
            else:
                reward_kwargs[key] = inputs[key]

        # Calculate rewards using reward functions
        rewards = self._calculate_rewards_from_functions(
            prompts=2 * prompts, completions=completions, completion_ids_list=completion_ids_list, **reward_kwargs
        )

        # Apply missing EOS penalty if configured
        if self.args.missing_eos_penalty is not None:
            rewards[~contain_eos_token] -= self.args.missing_eos_penalty

        # Split rewards into chosen/rejected pairs
        first_half, second_half = rewards.split(batch_size)
        mask = first_half >= second_half

        batch_range = torch.arange(batch_size, device=device)
        chosen_indices = batch_range + (~mask * batch_size)
        rejected_indices = batch_range + (mask * batch_size)

        # Build tensor so that the first half is the chosen examples and the second half the rejected examples
        cr_indices = torch.cat((chosen_indices, rejected_indices), dim=0)  # cr = chosen and rejected
        cr_logprobs = logprobs[cr_indices]
        cr_ref_logprobs = ref_logprobs[cr_indices]

        # mask out the padding tokens
        padding_mask = ~completion_mask.bool()
        cr_padding_mask = padding_mask[cr_indices]

        cr_logprobs_sum = (cr_logprobs * ~cr_padding_mask).sum(1)
        cr_ref_logprobs_sum = (cr_ref_logprobs * ~cr_padding_mask).sum(1)

        # Split the chosen and rejected examples
        chosen_logprobs_sum, rejected_logprobs_sum = torch.split(cr_logprobs_sum, batch_size)
        chosen_ref_logprobs_sum, rejected_ref_logprobs_sum = torch.split(cr_ref_logprobs_sum, batch_size)
        pi_logratios = chosen_logprobs_sum - rejected_logprobs_sum
        ref_logratios = chosen_ref_logprobs_sum - rejected_ref_logprobs_sum

        logits = pi_logratios - ref_logratios

        if self.args.loss_type == "sigmoid":
            losses = -F.logsigmoid(self.beta * logits)
        elif self.args.loss_type == "ipo":
            losses = (logits - 1 / (2 * self.beta)) ** 2
        else:
            raise NotImplementedError(f"invalid loss type {self.args.loss_type}")

        loss = losses.mean()

        # Log everything
        if self.reward_funcs is not None:
            # When using reward_funcs, we have rewards instead of scores
            scores_margin = rewards[chosen_indices] - rewards[rejected_indices]
            self.stats["objective/scores_margin"].append(
                self.accelerator.gather_for_metrics(scores_margin.mean()).mean().item()
            )
            self.stats["objective/scores"].append(self.accelerator.gather_for_metrics(rewards.mean()).mean().item())
        self.stats["val/contain_eos_token"].append(contain_eos_token.float().mean().item())
        self.stats["logps/chosen"].append(self.accelerator.gather_for_metrics(chosen_logprobs_sum).mean().item())
        self.stats["logps/rejected"].append(self.accelerator.gather_for_metrics(rejected_logprobs_sum).mean().item())

        kl = logprobs - ref_logprobs
        mean_kl = kl.sum(1).mean()
        self.stats["objective/kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        non_score_reward = (-self.beta * kl).sum(1)
        mean_non_score_reward = non_score_reward.mean()
        self.stats["objective/non_score_reward"].append(
            self.accelerator.gather_for_metrics(mean_non_score_reward).mean().item()
        )
        if self.reward_funcs is not None:
            # Calculate RLHF reward by combining rewards with non_score_reward
            rlhf_reward = rewards + non_score_reward
            self.stats["objective/rlhf_reward"].append(self.accelerator.gather_for_metrics(rlhf_reward).mean().item())

        mean_entropy = -logprobs.sum(1).mean()
        self.stats["objective/entropy"].append(self.accelerator.gather_for_metrics(mean_entropy).mean().item())
        chosen_rewards = self.beta * (chosen_logprobs_sum - chosen_ref_logprobs_sum)
        gathered_chosen_rewards = self.accelerator.gather_for_metrics(chosen_rewards)
        self.stats["rewards/chosen"].append(gathered_chosen_rewards.mean().item())
        rejected_rewards = self.beta * (rejected_logprobs_sum - rejected_ref_logprobs_sum)
        gathered_rejected_rewards = self.accelerator.gather_for_metrics(rejected_rewards)
        self.stats["rewards/rejected"].append(gathered_rejected_rewards.mean().item())
        margin = gathered_chosen_rewards - gathered_rejected_rewards
        self.stats["rewards/margins"].append(margin.mean().item())
        accuracy = margin > 0
        self.stats["rewards/accuracies"].append(accuracy.float().mean().item())
        self.stats["beta"].append(self.beta)

        # Misalignment J(pi) = inf_alpha KL[pi || pi_ref * exp(alpha * r) / Z(alpha)] and its minimizer
        # alpha*, computed on the global batch over sequence-level trajectories. Both completions per
        # prompt (2 * batch_size samples in total) are iid draws from pi, so they are all used.
        seq_logprobs = (logprobs * ~padding_mask).sum(1)
        seq_ref_logprobs = (ref_logprobs * ~padding_mask).sum(1)
        seq_logratios = seq_logprobs - seq_ref_logprobs
        gathered_rewards = self.accelerator.gather_for_metrics(rewards.detach())
        gathered_logratios = self.accelerator.gather_for_metrics(seq_logratios.detach())
        alpha_star, misalignment = self._solve_misalignment(gathered_rewards, gathered_logratios)
        self.stats["objective/misalignment"].append(misalignment)
        self.stats["objective/alpha_star"].append(alpha_star)

        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            empty_cache()

        kwargs = {}

        # For LOMO optimizers you need to explicitly use the learning rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        self.accelerator.backward(loss, **kwargs)

        return loss.detach() / self.args.gradient_accumulation_steps
