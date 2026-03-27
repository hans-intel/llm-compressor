from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
import torch.nn as nn
from compressed_tensors.utils import align_module_device
from loguru import logger


class UninitializedLinear(nn.Linear):
    def reset_parameters(self) -> None:
        # The GPT-OSS conversion path overwrites all weights and biases.
        # Skip default initialization to avoid spending minutes on unused init.
        return


class LinearExpert(nn.Module):
    """
    One MoE expert with separate gate / up / down projections.

    This mirrors the GPT-OSS expert behavior:
        gate = clamp(gate_proj(x))
        up   = clamp(up_proj(x))
        glu  = gate * sigmoid(alpha * gate)
        y    = down_proj((up + 1) * glu)
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        alpha: float,
        limit: float,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.limit = limit

        self.gate_proj = UninitializedLinear(
            hidden_size,
            intermediate_size,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.up_proj = UninitializedLinear(
            hidden_size,
            intermediate_size,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.down_proj = UninitializedLinear(
            intermediate_size,
            hidden_size,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with align_module_device(self.gate_proj):
            gate = self.gate_proj(x)

        with align_module_device(self.up_proj):
            up = self.up_proj(x)

        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)

        glu = gate * torch.sigmoid(self.alpha * gate)
        act = (up + 1) * glu
        with align_module_device(self.down_proj):
            return self.down_proj(act)


class LinearExperts(nn.Module):
    """
    Container of multiple LinearExpert modules, driven by
    router_indices / routing_weights.

    This is the "separate gate/up" layout.
    It is meant to replace the original GPT-OSS `experts` submodule.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        alpha: float = 1.702,
        limit: float = 7.0,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.expert_dim = intermediate_size
        self.num_experts = num_experts
        self.alpha = alpha
        self.limit = limit

        self.experts = nn.ModuleList(
            [
                LinearExpert(
                    hidden_size,
                    intermediate_size,
                    alpha,
                    limit,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_experts)
            ]
        )

    @torch.no_grad()
    def copy_from_fused_weights(
        self,
        legacy_gate_up_W: torch.Tensor,  # [E, H, 2D]
        legacy_gate_up_b: torch.Tensor,  # [E, 2D]
        legacy_down_W: torch.Tensor,  # [E, D, H]
        legacy_down_b: torch.Tensor,  # [E, H]
    ) -> None:
        """
        De-interleave fused gate_up weights/bias and copy into separate gate/up experts.
        """
        E, H, twoD = legacy_gate_up_W.shape
        assert E == self.num_experts
        D = twoD // 2
        assert D == self.expert_dim

        for i in range(E):
            Wi = legacy_gate_up_W[i]  # [H, 2D]
            bi = legacy_gate_up_b[i]  # [2D]

            Wg = Wi[:, 0::2].contiguous()  # [H, D]
            Wu = Wi[:, 1::2].contiguous()  # [H, D]
            bg = bi[0::2].contiguous()  # [D]
            bu = bi[1::2].contiguous()  # [D]

            expert = self.experts[i]
            expert.gate_proj.weight.copy_(Wg.t())
            expert.gate_proj.bias.copy_(bg)
            expert.up_proj.weight.copy_(Wu.t())
            expert.up_proj.bias.copy_(bu)

            expert.down_proj.weight.copy_(legacy_down_W[i].t())
            expert.down_proj.bias.copy_(legacy_down_b[i])

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, T, H]
        router_indices: Optional[
            torch.Tensor
        ] = None,  # [B, T, top_k] or [tokens, top_k]
        routing_weights: Optional[torch.Tensor] = None,  # [B, T, E] or [tokens, E]
    ) -> torch.Tensor:
        """
        Implements the MoE computation using the router outputs.

        This is compatible with the GPT-OSS MoE call pattern:
            experts(hidden_states, router_indices, routing_weights)
        """
        assert (
            routing_weights is not None and router_indices is not None
        ), "router inputs required"

        # Normalize shapes to [tokens, H], [tokens, top_k], [tokens, E]
        if hidden_states.dim() == 3:
            B, T, H = hidden_states.shape
            x = hidden_states.reshape(-1, H)
        else:
            # Already flattened
            B, _ = 1, hidden_states.shape[0]
            H = hidden_states.shape[-1]
            x = hidden_states

        if router_indices.dim() == 3:
            router_indices = router_indices.reshape(-1, router_indices.shape[-1])
        if routing_weights.dim() == 3:
            routing_weights = routing_weights.reshape(-1, routing_weights.shape[-1])

        num_experts_plus_dummy = routing_weights.shape[1]
        out = torch.zeros_like(x)

        # GPT-OSS router uses an extra "no expert" bucket at index E
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                router_indices, num_classes=num_experts_plus_dummy
            ).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for idx in expert_hit:
            e = idx[0].item()
            if e == self.num_experts:
                # Skip "no expert" bucket
                continue

            _, token_idx = torch.where(expert_mask[e])
            xi = x[token_idx]

            expert = self.experts[e]
            yi = expert(xi)

            w = routing_weights[token_idx, e, None]
            out.index_add_(0, token_idx, (yi * w).to(out.dtype))

        return out.view(B, -1, H)


@dataclass
class ExpertMeta:
    path: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    device: torch.device
    dtype: torch.dtype


def get_module_by_path(root: nn.Module, dotpath: str) -> nn.Module:
    m: nn.Module = root
    if not dotpath:
        return root
    for p in dotpath.split("."):
        m = getattr(m, p)
    return m


def set_module_by_path(root: nn.Module, dotpath: str, new_module: nn.Module) -> None:
    parts = dotpath.split(".")
    parent = get_module_by_path(root, ".".join(parts[:-1]))
    setattr(parent, parts[-1], new_module)


def find_experts(
    model: nn.Module,
    target_layer_indices: Iterable[int] | None = None,
) -> List[ExpertMeta]:
    """
    Locate GPT-OSS MoE expert modules under model.model.layers[*].mlp.experts.
    """
    metas: List[ExpertMeta] = []
    target_layer_index_set = (
        set(target_layer_indices) if target_layer_indices is not None else None
    )
    for li, layer in enumerate(model.model.layers):
        if target_layer_index_set is not None and li not in target_layer_index_set:
            continue
        experts = layer.mlp.experts
        device = next(experts.parameters(), torch.zeros(())).device
        dtype = next(experts.parameters(), torch.zeros(())).dtype
        intermediate = getattr(experts, "expert_dim", None)
        if intermediate is None:
            intermediate = getattr(experts, "intermediate_size")

        metas.append(
            ExpertMeta(
                path=f"model.layers.{li}.mlp.experts",
                hidden_size=experts.hidden_size,
                intermediate_size=intermediate,
                num_experts=experts.num_experts,
                device=device,
                dtype=dtype,
            )
        )
    return metas


def convert_model_for_quantization_gptoss(
    model: nn.Module,
    target_layer_indices: Iterable[int] | None = None,
) -> None:
    """
    In-place conversion of a GPT-OSS model:

    - Finds all fused MoE expert blocks (with gate_up_proj/down_proj).
    - Replaces them with LinearExperts that expose plain nn.Linear
      parameters (gate_proj, up_proj, down_proj), which play nicely
      with LLM Compressor W4A8 quantization.
    """

    try:
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    except ImportError:
        convert_moe_packed_tensors = None

    def resolve_legacy_tensor(
        legacy: nn.Module,
        module_path: str,
        name: str,
    ) -> torch.Tensor:
        tensor = getattr(legacy, name)
        if isinstance(tensor, torch.Tensor) and tensor.device.type != "meta":
            return tensor

        hf_hook = getattr(legacy, "_hf_hook", None)
        weights_map = getattr(hf_hook, "weights_map", None)
        full_name = f"{module_path}.{name}"

        if convert_moe_packed_tensors is not None and name in {
            "gate_up_proj",
            "down_proj",
        }:
            blocks_name = f"{name}_blocks"
            scales_name = f"{name}_scales"
            full_blocks_name = f"{module_path}.{blocks_name}"
            full_scales_name = f"{module_path}.{scales_name}"
            blocks = getattr(legacy, blocks_name, None)
            scales = getattr(legacy, scales_name, None)
            if weights_map is not None:
                if not isinstance(blocks, torch.Tensor) or blocks.device.type == "meta":
                    try:
                        blocks = weights_map[full_blocks_name]
                    except KeyError:
                        try:
                            blocks = weights_map[blocks_name]
                        except KeyError:
                            blocks = blocks
                if not isinstance(scales, torch.Tensor) or scales.device.type == "meta":
                    try:
                        scales = weights_map[full_scales_name]
                    except KeyError:
                        try:
                            scales = weights_map[scales_name]
                        except KeyError:
                            scales = scales

            if isinstance(blocks, torch.Tensor) and isinstance(scales, torch.Tensor):
                if torch.is_floating_point(blocks):
                    blocks = blocks.to(torch.uint8)
                if torch.is_floating_point(scales):
                    scales = scales.to(torch.uint8)
                return convert_moe_packed_tensors(blocks, scales, dtype=torch.bfloat16)

        if weights_map is not None:
            try:
                resolved = weights_map[full_name]
            except KeyError:
                resolved = weights_map[name]
            if isinstance(resolved, torch.Tensor):
                return resolved

        raise RuntimeError(
            f"Unable to materialize GPT-OSS expert tensor '{name}' from {legacy.__class__.__name__}"
        )

    metas = find_experts(model, target_layer_indices=target_layer_indices)
    for meta in metas:
        legacy = get_module_by_path(model, meta.path)

        # Sanity check that this is the fused layout we expect.
        if not all(
            hasattr(legacy, attr)
            for attr in [
                "gate_up_proj",
                "gate_up_proj_bias",
                "down_proj",
                "down_proj_bias",
            ]
        ):
            continue

        try:
            legacy_gate_up_W = resolve_legacy_tensor(
                legacy,
                meta.path,
                "gate_up_proj",
            )
            legacy_gate_up_b = resolve_legacy_tensor(
                legacy,
                meta.path,
                "gate_up_proj_bias",
            )
            legacy_down_W = resolve_legacy_tensor(
                legacy,
                meta.path,
                "down_proj",
            )
            legacy_down_b = resolve_legacy_tensor(
                legacy,
                meta.path,
                "down_proj_bias",
            )
        except Exception as exc:
            if getattr(model, "_llmc_skip_unmaterializable_expert_layers", False):
                logger.warning(
                    "Skipping GPT-OSS expert conversion for {} because fused expert "
                    "tensors could not be materialized from the current offload map: {}",
                    meta.path,
                    exc,
                )
                continue
            raise

        execution_device = legacy_gate_up_W.device
        if execution_device.type == "meta":
            execution_device = torch.device("cpu")

        execution_dtype = legacy_gate_up_W.dtype

        new_exp = LinearExperts(
            hidden_size=meta.hidden_size,
            intermediate_size=meta.intermediate_size,
            num_experts=meta.num_experts,
            device=execution_device,
            dtype=execution_dtype,
        )

        new_exp.copy_from_fused_weights(
            legacy_gate_up_W=legacy_gate_up_W,
            legacy_gate_up_b=legacy_gate_up_b,
            legacy_down_W=legacy_down_W,
            legacy_down_b=legacy_down_b,
        )

        set_module_by_path(model, meta.path, new_exp)
