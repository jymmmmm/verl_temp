# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import itertools
import logging
import os
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, get_policy_loss_fn, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_id, get_device_name, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
import numpy as np
if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            for key in micro_batch["multi_modal_inputs"][0].keys():
                # Special handling for MiniCPM-o model: pixel_values, image_bound, and tgt_sizes
                # need different concatenation strategies compared to other multimodal inputs
                if (key == "pixel_values" and isinstance(micro_batch["multi_modal_inputs"][0]["pixel_values"], list)) or key == "image_bound" or key == "tgt_sizes":
                    # For MiniCPM-o: keep as list structure instead of concatenating tensors
                    multi_modal_inputs[key] = [inputs[key] for inputs in micro_batch["multi_modal_inputs"]]
                else:
                    multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                if "multi_modal_inputs" in micro_batch:
                    # MiniCPM-o specific processing for image bounds and pixel values
                    if "image_bound" in multi_modal_inputs:
                        # Adjust image bounds based on left padding and cumulative sequence lengths
                        # This is necessary for MiniCPM-o's vision-language alignment
                        left_padding_length = torch.argmax(attention_mask, dim=1)
                        image_bounds = []
                        for i in range(len(multi_modal_inputs["image_bound"])):
                            image_bound = multi_modal_inputs["image_bound"][i].to(left_padding_length.device) - left_padding_length[i] + cu_seqlens[i]
                            image_bounds.append(image_bound)
                        multi_modal_inputs["image_bound"] = [torch.vstack(image_bounds)]
                        # Flatten pixel values list for MiniCPM-o processing
                        pixel_values = []
                        for i in range(len(multi_modal_inputs["pixel_values"])):
                            pixel_values.extend([p for p in multi_modal_inputs["pixel_values"][i]])
                        multi_modal_inputs["pixel_values"] = [pixel_values]
                    # Handle target sizes for MiniCPM-o vision processing
                    if "tgt_sizes" in multi_modal_inputs:
                        multi_modal_inputs["tgt_sizes"] = [torch.vstack(multi_modal_inputs["tgt_sizes"])]

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch.keys()
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        def _get_micro_batches(data: DataProto) -> Tuple[list, list | None]:
            select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
            batch = data.select(batch_keys=select_keys).batch
            has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch

            if has_multi_modal_inputs:
                all_multi_modal_inputs_list = data.non_tensor_batch["multi_modal_inputs"]
                if use_dynamic_bsz:
                    max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
                    rearranged_text_micro_batches, textual_indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)

                    final_micro_batches_list = []
                    for i, text_mb_td in enumerate(rearranged_text_micro_batches):
                        current_original_indices = textual_indices[i]
                        current_mm_inputs_list = [all_multi_modal_inputs_list[idx] for idx in current_original_indices]

                        mb_dict = {k: v for k, v in text_mb_td.items()}
                        mb_dict["multi_modal_inputs"] = current_mm_inputs_list
                        final_micro_batches_list.append(mb_dict)
                    return final_micro_batches_list, textual_indices
                else:
                    num_micro_batches = batch.batch_size[0] // micro_batch_size
                    micro_batches_dp = data.chunk(num_micro_batches)
                    return micro_batches_dp, None
            elif use_dynamic_bsz:
                max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
                return micro_batches, indices
            else:
                micro_batches = batch.split(micro_batch_size)
                return micro_batches, None

        micro_batches, indices = _get_micro_batches(data)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if calculate_entropy:
                entropys = entropys[revert_indices]

        return log_probs, entropys

    # @GPUMemoryLogger(role="dp actor", logger=logger)
    # def update_policy(self, data: DataProto):
    #     # make sure we are in training mode
    #     self.debug_config_check()
    #     self.actor_module.train()

    #     temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
    #     multi_turn = data.meta_info.get("multi_turn", False)

    #     select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
    #     if multi_turn:
    #         select_keys.append("loss_mask")
    #     if self.config.use_kl_loss:
    #         select_keys.append("ref_log_prob")
    #     batch = data.select(batch_keys=select_keys).batch
    #     has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

    #     # Split to make minibatch iterator for updating the actor
    #     # See PPO paper for details. https://arxiv.org/abs/1707.06347
    #     if has_multi_modal_inputs:
    #         num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
    #         non_tensor_select_keys = ["multi_modal_inputs"]
    #         dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
    #     else:
    #         dataloader = batch.split(self.config.ppo_mini_batch_size)

    #     metrics = {}
    #     for epoch in range(self.config.ppo_epochs):
    #         for batch_idx, data in enumerate(dataloader):
    #             # split batch into micro_batches
    #             mini_batch = data
    #             if has_multi_modal_inputs:
    #                 micro_batches = []
    #                 if self.config.use_dynamic_bsz:
    #                     all_multi_modal_inputs_list = data.non_tensor_batch["multi_modal_inputs"]
    #                     batch_tensordict_for_rearrange = data.batch

    #                     max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
    #                     rearranged_text_micro_batches_tds, textual_indices = rearrange_micro_batches(batch=batch_tensordict_for_rearrange, max_token_len=max_token_len)

    #                     for current_original_indices, text_mb_td in zip(textual_indices, rearranged_text_micro_batches_tds):
    #                         current_mm_inputs_list = [all_multi_modal_inputs_list[idx] for idx in current_original_indices]
    #                         mb_dict = {k: v for k, v in text_mb_td.items()}
    #                         mb_dict["multi_modal_inputs"] = current_mm_inputs_list
    #                         micro_batches.append(mb_dict)
    #                 else:
    #                     self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
    #                     num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
    #                     micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
    #             elif self.config.use_dynamic_bsz:
    #                 max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
    #                 micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
    #             else:
    #                 self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
    #                 # split batch into micro_batches
    #                 micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

    #             self.actor_optimizer.zero_grad()

    #             for data in micro_batches:
    #                 # Support all hardwares
    #                 if isinstance(data, DataProto):
    #                     data = {**data.batch.to(get_device_id()), **data.non_tensor_batch}
    #                 elif isinstance(data, dict):
    #                     for k, v in data.items():
    #                         if isinstance(v, torch.Tensor):
    #                             data[k] = v.to(get_device_id())
    #                         elif k == "multi_modal_inputs" and v is not None:
    #                             data[k] = [{kk: vv.to(get_device_id()) for kk, vv in item_dict.items()} for item_dict in v]
    #                         else:
    #                             data[k] = v
    #                 else:
    #                     data = data.to(get_device_id())  # actor device is cpu when using offload
    #                 responses = data["responses"]
    #                 response_length = responses.size(1)
    #                 attention_mask = data["attention_mask"]
    #                 if multi_turn:
    #                     response_mask = data["loss_mask"][:, -response_length:]
    #                 else:
    #                     response_mask = attention_mask[:, -response_length:]

    #                 old_log_prob = data["old_log_probs"]
    #                 advantages = data["advantages"]

    #                 clip_ratio = self.config.clip_ratio
    #                 clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
    #                 clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
    #                 clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
    #                 entropy_coeff = self.config.entropy_coeff
    #                 loss_agg_mode = self.config.loss_agg_mode

    #                 # all return: (bsz, response_length)
    #                 calculate_entropy = False
    #                 if entropy_coeff != 0:
    #                     calculate_entropy = True
    #                 entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

    #                 loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

    #                 if self.config.policy_loss.loss_mode == "vanilla":
    #                     pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
    #                         old_log_prob=old_log_prob,
    #                         log_prob=log_prob,
    #                         advantages=advantages,
    #                         response_mask=response_mask,
    #                         cliprange=clip_ratio,
    #                         cliprange_low=clip_ratio_low,
    #                         cliprange_high=clip_ratio_high,
    #                         clip_ratio_c=clip_ratio_c,
    #                         loss_agg_mode=loss_agg_mode,
    #                     )
    #                 else:
    #                     policy_loss_fn = get_policy_loss_fn(loss_mode)
    #                     pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, self.config)

    #                 if entropy_coeff != 0:
    #                     entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    #                     # compute policy loss
    #                     policy_loss = pg_loss - entropy_loss * entropy_coeff
    #                 else:
    #                     policy_loss = pg_loss

    #                 if self.config.use_kl_loss:
    #                     ref_log_prob = data["ref_log_prob"]
    #                     # compute kl loss
    #                     kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
    #                     kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    #                     policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
    #                     metrics["actor/kl_loss"] = kl_loss.detach().item()
    #                     metrics["actor/kl_coef"] = self.config.kl_loss_coef

    #                 if self.config.use_dynamic_bsz:
    #                     # relative to the dynamic bsz
    #                     loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
    #                 else:
    #                     loss = policy_loss / self.gradient_accumulation
    #                 loss.backward()

    #                 data = {
    #                     "actor/pg_loss": pg_loss.detach().item(),
    #                     "actor/pg_clipfrac": pg_clipfrac.detach().item(),
    #                     "actor/ppo_kl": ppo_kl.detach().item(),
    #                     "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
    #                 }
    #                 append_to_dict(metrics, data)

    #             grad_norm = self._optimizer_step()
    #             data = {"actor/grad_norm": grad_norm.detach().item()}
    #             append_to_dict(metrics, data)
    #     self.actor_optimizer.zero_grad()
    #     return metrics
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        # 🟢 调试位置1: 检查输入数据
        print(f"\n{'='*60}")
        print(f"🔍 UPDATE_POLICY DEBUG - Temperature: {temperature}")
        print(f"{'='*60}")
        
        # 检查advantages和old_log_probs
        if 'advantages' in data.batch:
            advantages = data.batch['advantages']
            print(f"📊 INPUT ADVANTAGES STATS:")
            print(f"  Shape: {advantages.shape}")
            print(f"  Mean: {advantages.mean():.6f}")
            print(f"  Std: {advantages.std():.6f}")
            print(f"  Min: {advantages.min():.6f}")
            print(f"  Max: {advantages.max():.6f}")
            
            # 检查异常值
            if advantages.abs().max() > 10:
                print(f"  ⚠️  WARNING: Large advantages! Max abs: {advantages.abs().max():.6f}")
            if torch.isnan(advantages).any():
                print(f"  ❌ ERROR: NaN in advantages!")
            if torch.isinf(advantages).any():
                print(f"  ❌ ERROR: Inf in advantages!")
        
        if 'old_log_probs' in data.batch:
            old_log_probs = data.batch['old_log_probs']
            print(f"🎯 OLD LOG PROBS STATS:")
            print(f"  Shape: {old_log_probs.shape}")
            print(f"  Mean: {old_log_probs.mean():.6f}")
            print(f"  Std: {old_log_probs.std():.6f}")
            print(f"  Range: [{old_log_probs.min():.6f}, {old_log_probs.max():.6f}]")

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        total_mini_batches = 0
        
        for epoch in range(self.config.ppo_epochs):
            print(f"\n🔄 EPOCH {epoch}")
            
            for batch_idx, data in enumerate(dataloader):
                print(f"\n  📦 Mini-batch {batch_idx}:")
                
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    # ... 多模态处理代码 ...
                    micro_batches = []
                    if self.config.use_dynamic_bsz:
                        all_multi_modal_inputs_list = data.non_tensor_batch["multi_modal_inputs"]
                        batch_tensordict_for_rearrange = data.batch

                        max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                        rearranged_text_micro_batches_tds, textual_indices = rearrange_micro_batches(batch=batch_tensordict_for_rearrange, max_token_len=max_token_len)

                        for current_original_indices, text_mb_td in zip(textual_indices, rearranged_text_micro_batches_tds):
                            current_mm_inputs_list = [all_multi_modal_inputs_list[idx] for idx in current_original_indices]
                            mb_dict = {k: v for k, v in text_mb_td.items()}
                            mb_dict["multi_modal_inputs"] = current_mm_inputs_list
                            micro_batches.append(mb_dict)
                    else:
                        self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                        num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                        micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                print(f"    Split into {len(micro_batches)} micro-batches")
                print(f"    Gradient accumulation steps: {getattr(self, 'gradient_accumulation', 'dynamic')}")

                self.actor_optimizer.zero_grad()

                for micro_idx, data in enumerate(micro_batches):
                    print(f"\n    🔬 Micro-batch {micro_idx}:")
                    
                    # Support all hardwares - 数据转移到GPU
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_device_id()), **data.non_tensor_batch}
                    elif isinstance(data, dict):
                        for k, v in data.items():
                            if isinstance(v, torch.Tensor):
                                data[k] = v.to(get_device_id())
                            elif k == "multi_modal_inputs" and v is not None:
                                data[k] = [{kk: vv.to(get_device_id()) for kk, vv in item_dict.items()} for item_dict in v]
                            else:
                                data[k] = v
                    else:
                        data = data.to(get_device_id())

                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    # 🟢 检查micro-batch数据
                    print(f"      Micro-batch size: {advantages.shape[0]}")
                    print(f"      Response length: {response_length}")
                    print(f"      Advantages - mean: {advantages.mean():.6f}, std: {advantages.std():.6f}")
                    print(f"      Old log prob - mean: {old_log_prob.mean():.6f}, std: {old_log_prob.std():.6f}")
                    print(f"      Response mask sum: {response_mask.sum().item()}")
                    
                    # 检查异常值
                    if advantages.abs().max() > 20:
                        print(f"      ⚠️  EXTREME advantages in micro-batch: max={advantages.max():.6f}, min={advantages.min():.6f}")

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    print(f"      Config - clip_ratio: {clip_ratio}, entropy_coeff: {entropy_coeff}")
                    print(f"      Loss agg mode: {loss_agg_mode}")

                    # Forward pass
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    # 🟢 检查forward pass输出
                    print(f"      Forward pass results:")
                    print(f"        New log prob - mean: {log_prob.mean():.6f}, std: {log_prob.std():.6f}")
                    if calculate_entropy:
                        print(f"        Entropy - mean: {entropy.mean():.6f}, std: {entropy.std():.6f}")
                    
                    # 检查log prob变化
                    log_prob_diff = log_prob - old_log_prob
                    print(f"        Log prob difference - mean: {log_prob_diff.mean():.6f}, std: {log_prob_diff.std():.6f}")
                    if log_prob_diff.abs().max() > 10:
                        print(f"        ⚠️  Large log prob changes! Max diff: {log_prob_diff.abs().max():.6f}")

                    # Policy loss computation
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    print(f"      Using loss mode: {loss_mode}")

                    if self.config.policy_loss.loss_mode == "vanilla":
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                    else:
                        policy_loss_fn = get_policy_loss_fn(loss_mode)
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, self.config)

                    # 🟢 检查policy loss结果
                    print(f"      Policy loss results:")
                    print(f"        PG loss: {pg_loss.item():.6f}")
                    print(f"        Clip fraction: {pg_clipfrac.item():.6f}")
                    print(f"        PPO KL: {ppo_kl.item():.6f}")
                    print(f"        Clip fraction lower: {pg_clipfrac_lower.item():.6f}")

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                        print(f"        Entropy loss: {entropy_loss.item():.6f}")
                        print(f"        Policy loss (with entropy): {policy_loss.item():.6f}")
                    else:
                        policy_loss = pg_loss

                    # KL loss
                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        print(f"        KL loss: {kl_loss.item():.6f}")
                        print(f"        KL coeff: {self.config.kl_loss_coef}")
                        
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef
                        
                        if kl_loss.item() > 5.0:
                            print(f"        ⚠️  WARNING: Very large KL loss!")

                    # Final loss scaling
                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    
                    print(f"      Final scaled loss: {loss.item():.6f}")
                    
                    # 🟢 检查loss合理性
                    if abs(loss.item()) > 100:
                        print(f"      ❌ EXTREME LOSS: {loss.item():.6f}")
                    if torch.isnan(loss):
                        print(f"      ❌ NaN LOSS!")
                    if torch.isinf(loss):
                        print(f"      ❌ Inf LOSS!")

                    # Backward pass
                    print(f"      🔙 Executing backward pass...")
                    loss.backward()
                    
                    # 🟢 立即检查梯度状态
                    print(f"      📈 POST-BACKWARD GRADIENT CHECK:")
                    total_grad_norm_squared = 0.0
                    large_grad_params = []
                    nan_grad_params = []
                    inf_grad_params = []
                    
                    for name, param in self.actor_module.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm().item()
                            total_grad_norm_squared += grad_norm ** 2
                            
                            if grad_norm > 5.0:
                                large_grad_params.append((name, grad_norm))
                            if torch.isnan(param.grad).any():
                                nan_grad_params.append(name)
                            if torch.isinf(param.grad).any():
                                inf_grad_params.append(name)
                    
                    total_grad_norm = total_grad_norm_squared ** 0.5
                    print(f"        Total gradient norm: {total_grad_norm:.6f}")
                    
                    if large_grad_params:
                        print(f"        🔥 {len(large_grad_params)} params with large gradients (>5.0):")
                        for name, norm in large_grad_params[:3]:  # 只显示前3个
                            print(f"          {name[:50]}...: {norm:.6f}")
                        if len(large_grad_params) > 3:
                            print(f"          ... and {len(large_grad_params) - 3} more")
                    
                    if nan_grad_params:
                        print(f"        ❌ {len(nan_grad_params)} params with NaN gradients:")
                        for name in nan_grad_params[:3]:
                            print(f"          {name[:50]}...")
                    
                    if inf_grad_params:
                        print(f"        ❌ {len(inf_grad_params)} params with Inf gradients:")
                        for name in inf_grad_params[:3]:
                            print(f"          {name[:50]}...")

                    # Collect metrics
                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                # Optimizer step after all micro-batches
                print(f"    🎯 Applying optimizer step...")
                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
                
                print(f"    ✅ Mini-batch {batch_idx} completed. Final grad norm: {grad_norm.item():.6f}")
                
                # 检查optimizer step后的梯度范数
                if grad_norm.item() > 10.0:
                    print(f"    ⚠️  WARNING: Large gradient norm after optimizer step!")
                
                total_mini_batches += 1

        self.actor_optimizer.zero_grad()
        
        # 🟢 最终统计
        print(f"\n📋 TRAINING SUMMARY:")
        print(f"  Total epochs: {self.config.ppo_epochs}")
        print(f"  Total mini-batches processed: {total_mini_batches}")
        print(f"  Use KL loss: {self.config.use_kl_loss}")
        print(f"  Use dynamic batch size: {self.config.use_dynamic_bsz}")
        
        # 统计所有metrics
        print(f"\n📊 METRICS SUMMARY:")
        for key, values in metrics.items():
            if isinstance(values, list) and len(values) > 0:
                mean_val = np.mean(values)
                std_val = np.std(values) if len(values) > 1 else 0.0
                max_val = max(values)
                min_val = min(values)
                print(f"  {key}:")
                print(f"    mean={mean_val:.6f}, std={std_val:.6f}")
                print(f"    range=[{min_val:.6f}, {max_val:.6f}]")
            elif isinstance(values, (int, float)):
                print(f"  {key}: {values:.6f}")
        
        print(f"{'='*60}\n")
    
        return metrics
    
    def debug_tensor_stats(self, tensor, name, threshold=10.0):
        """打印张量的详细统计信息"""
        if tensor is None:
            print(f"  {name}: None")
            return
            
        print(f"  {name}:")
        print(f"    Shape: {tensor.shape}")
        print(f"    Mean: {tensor.mean().item():.6f}")
        print(f"    Std: {tensor.std().item():.6f}")
        print(f"    Min: {tensor.min().item():.6f}")
        print(f"    Max: {tensor.max().item():.6f}")
        
        # 检查异常值
        if tensor.abs().max() > threshold:
            print(f"    ⚠️  Values exceed threshold {threshold}")
        if torch.isnan(tensor).any():
            print(f"    ❌ Contains NaN values!")
        if torch.isinf(tensor).any():
            print(f"    ❌ Contains Inf values!")
    
    def debug_gradient_explosion_check(self):
        """检查梯度爆炸的具体情况"""
        print(f"\n🚨 GRADIENT EXPLOSION ANALYSIS:")
        
        layer_grad_norms = {}
        for name, param in self.actor_module.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                layer_type = name.split('.')[0] if '.' in name else name
                
                if layer_type not in layer_grad_norms:
                    layer_grad_norms[layer_type] = []
                layer_grad_norms[layer_type].append(grad_norm)
        
        # 按层类型统计
        for layer_type, norms in layer_grad_norms.items():
            max_norm = max(norms)
            mean_norm = np.mean(norms)
            print(f"  {layer_type}: max={max_norm:.6f}, mean={mean_norm:.6f}, count={len(norms)}")
            
            if max_norm > 10.0:
                print(f"    🔥 CRITICAL: {layer_type} has extreme gradients!")
    
    def debug_loss_components_detailed(self, pg_loss, entropy_loss=None, kl_loss=None, policy_loss=None, final_loss=None):
        """详细分析各个loss组件"""
        print(f"\n🔍 DETAILED LOSS ANALYSIS:")
        print(f"  Policy Gradient Loss: {pg_loss.item():.6f}")
        
        if entropy_loss is not None:
            print(f"  Entropy Loss: {entropy_loss.item():.6f}")
            print(f"  Entropy Coefficient: {self.config.entropy_coeff}")
        
        if kl_loss is not None:
            print(f"  KL Loss: {kl_loss.item():.6f}")
            print(f"  KL Coefficient: {self.config.kl_loss_coef}")
            
        if policy_loss is not None:
            print(f"  Combined Policy Loss: {policy_loss.item():.6f}")
            
        if final_loss is not None:
            print(f"  Final Scaled Loss: {final_loss.item():.6f}")
            
            # 分析loss组件的相对大小
            if kl_loss is not None and entropy_loss is not None:
                print(f"  Loss Ratios:")
                print(f"    PG/KL: {pg_loss.item() / (kl_loss.item() + 1e-8):.3f}")
                print(f"    PG/Entropy: {pg_loss.item() / (entropy_loss.item() + 1e-8):.3f}")
    
    def debug_config_check(self):
        """检查关键配置参数"""
        print(f"\n⚙️  CONFIG CHECK:")
        print(f"  ppo_epochs: {self.config.ppo_epochs}")
        print(f"  ppo_mini_batch_size: {self.config.ppo_mini_batch_size}")
        print(f"  ppo_micro_batch_size_per_gpu: {getattr(self.config, 'ppo_micro_batch_size_per_gpu', 'Not set')}")
        print(f"  clip_ratio: {self.config.clip_ratio}")
        print(f"  entropy_coeff: {self.config.entropy_coeff}")
        print(f"  use_kl_loss: {self.config.use_kl_loss}")
        if self.config.use_kl_loss:
            print(f"  kl_loss_coef: {self.config.kl_loss_coef}")
            print(f"  kl_loss_type: {self.config.kl_loss_type}")
        print(f"  loss_agg_mode: {self.config.loss_agg_mode}")
        print(f"  use_dynamic_bsz: {self.config.use_dynamic_bsz}")
        
        # 检查可能导致梯度爆炸的配置
        if self.config.clip_ratio > 0.5:
            print(f"    ⚠️  Large clip_ratio may cause instability")
        if self.config.use_kl_loss and self.config.kl_loss_coef > 0.01:
            print(f"    ⚠️  Large kl_loss_coef may cause gradient explosion")
