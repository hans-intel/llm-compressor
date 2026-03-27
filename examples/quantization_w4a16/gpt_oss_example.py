import argparse
import contextlib
import faulthandler
import functools
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from datasets import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from llmcompressor import oneshot
from llmcompressor.modeling.gpt_oss import convert_model_for_quantization_gptoss
from llmcompressor.modifiers.quantization import GPTQModifier

DEFAULT_IGNORE = [
    "lm_head",
    "re:.*router.*",
    "re:.*self_attn.*",
    "re:.*mlp.gate$",
]


def log_phase(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[llmc_gpt_oss_gptq] {timestamp} {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def timed_phase(name: str):
    start = time.perf_counter()
    log_phase(f"{name} start")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log_phase(f"{name} done elapsed_seconds={elapsed:.2f}")


@contextlib.contextmanager
def watchdog(name: str, seconds: int):
    enabled = seconds > 0
    if enabled:
        faulthandler.enable(file=sys.stderr)
        faulthandler.dump_traceback_later(seconds, repeat=False, file=sys.stderr)
        log_phase(f"{name} watchdog enabled seconds={seconds}")
    try:
        yield
    finally:
        if enabled:
            faulthandler.cancel_dump_traceback_later()


def get_model_quantization_config(model: AutoModelForCausalLM) -> object | None:
    return getattr(model.config, "quantization_config", None)


def log_model_quantization_config(model: AutoModelForCausalLM) -> None:
    quantization_config = get_model_quantization_config(model)
    if quantization_config is None:
        log_phase("model config reports no pre-existing quantization_config")
        return

    log_phase(f"model quantization_config detected: {quantization_config}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize GPT-OSS with llm-compressor GPTQ on a single accelerator"
    )
    parser.add_argument("--model_name", required=True, help="Model path or Hugging Face model id")
    parser.add_argument("--dataset", required=True, help="Calibration dataset path (.parquet or pickle)")
    parser.add_argument("--text_column", default="text_input", help="Text column in the calibration dataframe")
    parser.add_argument("--bits", default=4, type=int, help="Weight quantization bit-width")
    parser.add_argument("--group_size", default=128, type=int, help="Weight group size")
    parser.add_argument("--block_size", default=128, type=int, help="GPTQ block size")
    parser.add_argument(
        "--dampening_frac",
        default=0.01,
        type=float,
        help="GPTQ Hessian dampening fraction",
    )
    parser.add_argument(
        "--actorder",
        default="static",
        choices=["static", "group", "weight"],
        help="GPTQ activation ordering mode",
    )
    parser.add_argument(
        "--offload_hessians",
        dest="offload_hessians",
        action="store_true",
        help="Offload GPTQ Hessians to CPU between uses to reduce memory",
    )
    parser.add_argument(
        "--no_offload_hessians",
        dest="offload_hessians",
        action="store_false",
        help="Keep GPTQ Hessians resident on the execution device",
    )
    parser.add_argument("--num_samples", default=128, type=int, help="Number of calibration samples")
    parser.add_argument("--max_length", default=512, type=int, help="Maximum calibration sequence length")
    parser.add_argument(
        "--sequential_targets",
        default=None,
        help=(
            "Optional comma-separated sequential targets passed to oneshot. "
            "Use model.layers.0 for a fast propagation smoke test on GPT-OSS."
        ),
    )
    parser.add_argument(
        "--gpt_oss_conversion_targets",
        default=None,
        help=(
            "Optional comma-separated GPT-OSS expert layers to convert before quantization. "
            "Use this to keep multi-subgraph smoke runs narrow without converting every MoE layer."
        ),
    )
    parser.add_argument(
        "--convert_only_sequential_targets",
        dest="convert_only_sequential_targets",
        action="store_true",
        help="Convert GPT-OSS experts only for the explicitly selected sequential targets",
    )
    parser.add_argument(
        "--no_convert_only_sequential_targets",
        dest="convert_only_sequential_targets",
        action="store_false",
        help="Convert GPT-OSS experts for every layer regardless of sequential_targets",
    )
    parser.add_argument(
        "--skip_save",
        dest="skip_save",
        action="store_true",
        help="Skip save_pretrained for fast smoke-test runs",
    )
    parser.add_argument(
        "--no_skip_save",
        dest="skip_save",
        action="store_false",
        help="Save the compressed model after quantization",
    )
    parser.add_argument(
        "--stop_after_first_propagation",
        dest="stop_after_first_propagation",
        action="store_true",
        help="Exit the sequential pipeline after the first target subgraph propagates",
    )
    parser.add_argument(
        "--no_stop_after_first_propagation",
        dest="stop_after_first_propagation",
        action="store_false",
        help="Continue through all sequential subgraphs",
    )
    parser.add_argument(
        "--max_sequential_subgraphs",
        default=None,
        type=int,
        help=(
            "Optional limit on the number of sequential subgraphs to execute. "
            "Use 2 to extend the smoke test through the second calibration pass."
        ),
    )
    parser.add_argument("--output_dir", default=None, help="Output directory for the quantized model")
    parser.add_argument(
        "--model_load_device_map",
        default="auto_offload",
        choices=["none", "auto", "auto_offload"],
        help="Model load device_map. Use auto_offload to let Accelerate place and offload parameters during load.",
    )
    parser.add_argument(
        "--offload_folder",
        default=None,
        help="Directory for disk offloading when using auto or auto_offload model loading.",
    )
    parser.add_argument(
        "--max_cpu_memory",
        default=None,
        help="Optional max CPU memory budget passed to from_pretrained, for example '500GiB'.",
    )
    parser.add_argument(
        "--bypass_divisibility_checks",
        dest="bypass_divisibility_checks",
        action="store_true",
        help="Skip llm-compressor's early group-size divisibility validation",
    )
    parser.add_argument(
        "--no_bypass_divisibility_checks",
        dest="bypass_divisibility_checks",
        action="store_false",
        help="Keep llm-compressor's early group-size divisibility validation enabled",
    )
    parser.add_argument(
        "--force_sequential_redispatch",
        dest="force_sequential_redispatch",
        action="store_true",
        help="Allow sequential redispatch even for accelerate-managed models so modules can be onloaded to XPU",
    )
    parser.add_argument(
        "--no_force_sequential_redispatch",
        dest="force_sequential_redispatch",
        action="store_false",
        help="Keep sequential redispatch disabled for accelerate-managed models",
    )
    parser.add_argument(
        "--watchdog_seconds",
        default=60,
        type=int,
        help="Emit periodic Python stack dumps if model load or expert conversion stalls",
    )
    parser.add_argument(
        "--mxfp4_dequantize",
        dest="mxfp4_dequantize",
        action="store_true",
        help="Materialize MXFP4 checkpoints into BF16 tensors during model load",
    )
    parser.add_argument(
        "--no_mxfp4_dequantize",
        dest="mxfp4_dequantize",
        action="store_false",
        help="Disable MXFP4 dequantization during model load",
    )
    parser.add_argument(
        "--trust_remote_code",
        dest="trust_remote_code",
        action="store_true",
        help="Allow custom model/tokenizer code",
    )
    parser.add_argument(
        "--no_trust_remote_code",
        dest="trust_remote_code",
        action="store_false",
        help="Disable custom model/tokenizer code",
    )
    parser.set_defaults(
        trust_remote_code=True,
        mxfp4_dequantize=True,
        bypass_divisibility_checks=True,
        force_sequential_redispatch=False,
        offload_hessians=False,
        convert_only_sequential_targets=False,
        skip_save=False,
        stop_after_first_propagation=False,
    )
    return parser.parse_args()


def load_dataframe(dataset_path: str) -> pd.DataFrame:
    if dataset_path.endswith(".parquet"):
        return pd.read_parquet(dataset_path)
    return pd.read_pickle(dataset_path)  # nosec B301


def build_model_load_kwargs(args: argparse.Namespace) -> dict[str, object]:
    config = AutoConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )

    quantization_config = getattr(config, "quantization_config", None)
    if args.mxfp4_dequantize and quantization_config is not None:
        quant_method = getattr(quantization_config, "quant_method", None)
        if quant_method is None and isinstance(quantization_config, dict):
            quant_method = quantization_config.get("quant_method")

        if quant_method == "mxfp4":
            log_phase("enabling MXFP4 dequantize=True during model load")
            if isinstance(quantization_config, dict):
                quantization_config["dequantize"] = True
            else:
                quantization_config.dequantize = True

    model_kwargs: dict[str, object] = {
        "config": config,
        "dtype": torch.bfloat16,
        "trust_remote_code": args.trust_remote_code,
    }

    if args.model_load_device_map == "none":
        model_kwargs["device_map"] = None
    elif args.model_load_device_map == "auto":
        model_kwargs["device_map"] = "auto"
    elif args.model_load_device_map == "auto_offload":
        model_kwargs["device_map"] = "auto"
        if args.max_cpu_memory is not None:
            model_kwargs["max_memory"] = {"cpu": args.max_cpu_memory}
        else:
            model_kwargs["max_memory"] = {
                "cpu": int(psutil.virtual_memory().available - int(5e9))
            }

    if args.offload_folder:
        model_kwargs["offload_folder"] = args.offload_folder

    return model_kwargs


def patch_partial_forward_offload() -> None:
    try:
        import compressed_tensors.offload.dispatch as ct_offload_dispatch
        import compressed_tensors.offload.module as ct_offload_module
        from compressed_tensors.utils import align_module_device
    except ImportError:
        return

    if getattr(ct_offload_module, "_llmc_partial_forward_patch", False):
        return

    OffloadCache = ct_offload_module.OffloadCache
    send_tensors = ct_offload_module.send_tensors

    def patched_offload_module(
        module: torch.nn.Module,
        onload_device: torch.device | str,
        offload_device: torch.device | str,
        **kwargs,
    ):
        if str(offload_device) == "meta":
            if not getattr(ct_offload_module, "_llmc_meta_skip_logged", False):
                log_phase(
                    "skipping LLMC offload wrapping for accelerate-managed meta-backed modules"
                )
                ct_offload_module._llmc_meta_skip_logged = True
            return module

        if isinstance(module._parameters, OffloadCache):
            raise ValueError(
                "Attempted to offload a module twice. "
                "Please call `remove_module_offload` first."
            )

        cache_cls = OffloadCache.cls_from_device(offload_device)
        module._parameters = cache_cls.from_mapping(
            module._parameters, onload_device, **kwargs
        )
        module._buffers = cache_cls.from_mapping(
            module._buffers, onload_device, **kwargs
        )

        original_forward = module.forward
        module._original_forward = original_forward
        module._original_forward_func = original_forward

        wraps_target = original_forward
        if isinstance(original_forward, functools.partial):
            wraps_target = original_forward.func
        elif hasattr(original_forward, "__func__"):
            wraps_target = original_forward.__func__

        @functools.wraps(wraps_target)
        def forward(*args, **kwargs):
            execution_device = None
            if not OffloadCache.onloading_disabled and isinstance(
                module._parameters, OffloadCache
            ):
                execution_device = module._parameters.onload_device
            else:
                execution_device = getattr(
                    getattr(module, "_hf_hook", None),
                    "execution_device",
                    None,
                )
                if execution_device is None and args:
                    execution_device = getattr(args[0], "device", None)
                if execution_device is None and isinstance(module, torch.nn.Embedding):
                    weight_device = getattr(module.weight, "device", None)
                    if weight_device is not None and weight_device.type != "meta":
                        execution_device = weight_device

            if execution_device is not None and torch.device(execution_device).type != "meta":
                args = send_tensors(args, device=execution_device)
                kwargs = send_tensors(kwargs, device=execution_device)
                with align_module_device(module, execution_device):
                    return module._original_forward(*args, **kwargs)

            return module._original_forward(*args, **kwargs)

        module.forward = forward
        return module

    def patched_remove_module_offload(
        module: torch.nn.Module,
        onload_tensors: bool = False,
    ):
        if isinstance(module._parameters, OffloadCache):
            assert isinstance(module._buffers, OffloadCache)

            if onload_tensors:
                module._parameters = {
                    name: module._parameters.onload(param)
                    for name, param in module._parameters.offloaded_values.items()
                }
                module._buffers = {
                    name: module._buffers.onload(param)
                    for name, param in module._buffers.offloaded_values.items()
                }
            else:
                module._parameters = module._parameters.offloaded_values
                module._buffers = module._buffers.offloaded_values

            module.forward = module._original_forward
            del module._original_forward
            del module._original_forward_func

    @contextlib.contextmanager
    def patched_unwrap_offload_forward(module: torch.nn.Module):
        if hasattr(module, "_original_forward"):
            offload_forward = module.forward
            module.forward = module._original_forward
            yield
            module._original_forward = module.forward
            module._original_forward_func = module.forward
            module.forward = offload_forward
        else:
            yield

    ct_offload_module.offload_module = patched_offload_module
    ct_offload_module.remove_module_offload = patched_remove_module_offload
    ct_offload_module.unwrap_offload_forward = patched_unwrap_offload_forward
    ct_offload_dispatch.offload_module = patched_offload_module
    ct_offload_module._llmc_partial_forward_patch = True
    log_phase("patched compressed_tensors offload for partial forward compatibility")


def patch_sequential_dispatch_for_accelerate(force_sequential_redispatch: bool) -> None:
    try:
        import llmcompressor.pipelines.sequential.helpers as seq_helpers
        import llmcompressor.pipelines.sequential.pipeline as seq_pipeline
    except ImportError:
        return

    if force_sequential_redispatch:
        log_phase(
            "leaving sequential redispatch enabled for accelerate-managed models; "
            "active modules may be onloaded to XPU"
        )
        return

    if getattr(seq_helpers, "_llmc_accelerate_dispatch_patch", False):
        return

    original_dispatch_for_sequential = seq_helpers.dispatch_for_sequential

    def patched_dispatch_for_sequential(
        model: torch.nn.Module,
        onload_device: torch.device | str | None = None,
        offload_device: torch.device | str | None = None,
    ) -> torch.nn.Module:
        if getattr(model, "_llmc_skip_from_accelerate", False):
            log_phase(
                "skipping sequential redispatch because model is already managed "
                "by accelerate auto-offload"
            )
            return model
        return original_dispatch_for_sequential(model, onload_device, offload_device)

    seq_helpers.dispatch_for_sequential = patched_dispatch_for_sequential
    seq_pipeline.dispatch_for_sequential = patched_dispatch_for_sequential
    seq_helpers._llmc_accelerate_dispatch_patch = True
    log_phase("patched sequential dispatch to skip accelerate-managed models")


def patch_quantized_forward_alignment() -> None:
    try:
        import compressed_tensors.quantization.lifecycle.forward as ct_q_forward
        from compressed_tensors.utils import align_module_device
    except ImportError:
        return

    if getattr(ct_q_forward, "_llmc_quant_forward_align_patch", False):
        return

    original_wrap_module_forward_quantized = ct_q_forward.wrap_module_forward_quantized

    def patched_wrap_module_forward_quantized(
        module: torch.nn.Module,
        scheme,
    ):
        original_wrap_module_forward_quantized(module, scheme)

        wrapped_forward = module.forward
        if hasattr(wrapped_forward, "__func__"):
            wrapped_forward_func = wrapped_forward.__func__
        else:
            wrapped_forward_func = wrapped_forward.func

        @functools.wraps(wrapped_forward_func)
        def aligned_forward(self, *args, **kwargs):
            input_tensor = args[0] if args else None
            execution_device = getattr(input_tensor, "device", None)
            with align_module_device(self, execution_device):
                return wrapped_forward_func.__get__(self, self.__class__)(
                    *args, **kwargs
                )

        module.forward = aligned_forward.__get__(module, module.__class__)

    ct_q_forward.wrap_module_forward_quantized = patched_wrap_module_forward_quantized
    ct_q_forward._llmc_quant_forward_align_patch = True
    log_phase("patched quantized forward to align module parameters before execution")


def patch_embedding_forward_alignment() -> None:
    if getattr(torch.nn.Embedding, "_llmc_input_align_patch", False):
        return

    original_forward = torch.nn.Embedding.forward

    @functools.wraps(original_forward)
    def patched_forward(self, input, *args, **kwargs):
        weight_device = getattr(self.weight, "device", None)
        if weight_device is not None and weight_device.type != "meta":
            input = input.to(device=weight_device)
        return original_forward(self, input, *args, **kwargs)

    torch.nn.Embedding.forward = patched_forward
    torch.nn.Embedding._llmc_input_align_patch = True
    log_phase("patched embedding forward to align index tensors before execution")


def patch_linear_forward_alignment() -> None:
    try:
        from compressed_tensors.utils import align_module_device
    except ImportError:
        return

    if getattr(torch.nn.Linear, "_llmc_input_align_patch", False):
        return

    original_forward = torch.nn.Linear.forward

    @functools.wraps(original_forward)
    def patched_forward(self, input, *args, **kwargs):
        weight_device = getattr(self.weight, "device", None)
        execution_device = weight_device
        if execution_device is None or execution_device.type == "meta":
            execution_device = getattr(input, "device", None)

        if execution_device is not None and execution_device.type != "meta":
            input = input.to(device=execution_device)
            with align_module_device(self, execution_device):
                return original_forward(self, input, *args, **kwargs)

        return original_forward(self, input, *args, **kwargs)

    torch.nn.Linear.forward = patched_forward
    torch.nn.Linear._llmc_input_align_patch = True
    log_phase("patched linear forward to align inputs before execution")


def patch_gpt_oss_rmsnorm_alignment() -> None:
    try:
        from compressed_tensors.utils import align_module_device
        from transformers.models.gpt_oss import modeling_gpt_oss
    except ImportError:
        return

    norm_cls = modeling_gpt_oss.GptOssRMSNorm
    if getattr(norm_cls, "_llmc_forward_align_patch", False):
        return

    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def patched_forward(self, hidden_states, *args, **kwargs):
        execution_device = getattr(hidden_states, "device", None)
        with align_module_device(self, execution_device):
            return original_forward(self, hidden_states, *args, **kwargs)

    norm_cls.forward = patched_forward
    norm_cls._llmc_forward_align_patch = True
    log_phase("patched GPT-OSS RMSNorm forward to align weights before execution")


def patch_gpt_oss_rotary_alignment() -> None:
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss
    except ImportError:
        return

    rotary_cls = modeling_gpt_oss.GptOssRotaryEmbedding
    if getattr(rotary_cls, "_llmc_forward_align_patch", False):
        return

    original_forward = rotary_cls.forward

    @functools.wraps(original_forward)
    def patched_forward(self, x, position_ids, *args, **kwargs):
        cos, sin = original_forward(self, x, position_ids, *args, **kwargs)
        return (
            cos.to(device=x.device, dtype=x.dtype),
            sin.to(device=x.device, dtype=x.dtype),
        )

    rotary_cls.forward = patched_forward
    rotary_cls._llmc_forward_align_patch = True
    log_phase("patched GPT-OSS rotary embedding to return cos/sin on the input device")

    if not getattr(modeling_gpt_oss, "_llmc_apply_rotary_align_patch", False):
        original_apply_rotary_pos_emb = modeling_gpt_oss.apply_rotary_pos_emb

        @functools.wraps(original_apply_rotary_pos_emb)
        def patched_apply_rotary_pos_emb(q, k, cos, sin, *args, **kwargs):
            cos = cos.to(device=q.device, dtype=q.dtype)
            sin = sin.to(device=q.device, dtype=q.dtype)
            return original_apply_rotary_pos_emb(q, k, cos, sin, *args, **kwargs)

        modeling_gpt_oss.apply_rotary_pos_emb = patched_apply_rotary_pos_emb
        modeling_gpt_oss._llmc_apply_rotary_align_patch = True
        log_phase("patched GPT-OSS apply_rotary_pos_emb to align cos/sin before execution")


def patch_gpt_oss_eager_attention_alignment() -> None:
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss
    except ImportError:
        return

    if getattr(modeling_gpt_oss, "_llmc_eager_attention_align_patch", False):
        return

    original_eager_attention_forward = modeling_gpt_oss.eager_attention_forward

    @functools.wraps(original_eager_attention_forward)
    def patched_eager_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        **kwargs,
    ):
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=query.device)
        sinks = getattr(module, "sinks", None)
        if sinks is not None and getattr(sinks, "device", None) != query.device:
            module.sinks = sinks.to(device=query.device)
        return original_eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )

    modeling_gpt_oss.eager_attention_forward = patched_eager_attention_forward
    modeling_gpt_oss._llmc_eager_attention_align_patch = True
    log_phase("patched GPT-OSS eager attention to align masks and sinks before execution")


def build_calibration_dataset(
    tokenizer: AutoTokenizer,
    dataset_path: str,
    text_column: str,
    max_length: int,
    num_samples: int,
) -> tuple[Dataset, int]:
    dataframe = load_dataframe(dataset_path)
    if text_column not in dataframe.columns:
        available = ", ".join(map(str, dataframe.columns.tolist()))
        raise ValueError(f"Missing text column '{text_column}'. Available columns: {available}")

    texts = dataframe[text_column].dropna().astype(str).tolist()[:num_samples]
    if not texts:
        raise ValueError("Calibration dataset is empty after filtering null rows")

    input_ids = []
    attention_masks = []

    for index, text in enumerate(texts, start=1):
        encoded = tokenizer(
            text,
            padding=False,
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
        )
        input_ids.append(encoded["input_ids"])
        attention_masks.append(encoded["attention_mask"])
        if index == 1 or index % 16 == 0 or index == len(texts):
            log_phase(f"tokenized_samples={index}/{len(texts)}")

    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": attention_masks}), len(texts)


def _is_ignored_module(module_name: str, ignore_patterns: list[str]) -> bool:
    for pattern in ignore_patterns:
        if pattern.startswith("re:"):
            if re.search(pattern[3:], module_name):
                return True
        elif module_name == pattern or module_name.endswith(f".{pattern}"):
            return True
    return False


def resolve_effective_group_size(model: torch.nn.Module, requested_group_size: int) -> int:
    effective_group_size = requested_group_size

    for module_name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if _is_ignored_module(module_name, DEFAULT_IGNORE):
            continue

        column_count = int(module.weight.shape[-1])
        effective_group_size = math.gcd(effective_group_size, column_count)

    if effective_group_size <= 0:
        raise ValueError("Failed to resolve a valid effective group size for GPTQ")

    if effective_group_size != requested_group_size:
        log_phase(
            "adjusting GPTQ group_size to satisfy strict divisibility in the "
            f"current llm-compressor observer path requested={requested_group_size} "
            f"effective={effective_group_size}"
        )

    return effective_group_size


def build_recipe(args: argparse.Namespace, group_size: int) -> GPTQModifier:
    return GPTQModifier(
        targets="Linear",
        ignore=DEFAULT_IGNORE,
        block_size=args.block_size,
        dampening_frac=args.dampening_frac,
        actorder=args.actorder,
        offload_hessians=args.offload_hessians,
        bypass_divisibility_checks=args.bypass_divisibility_checks,
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=args.bits,
                    type="int",
                    symmetric=True,
                    strategy="group",
                    group_size=group_size,
                ),
            )
        },
    )


def resolve_sequential_targets(value: str | None) -> list[str] | None:
    if value is None:
        return None

    targets = [target.strip() for target in value.split(",") if target.strip()]
    return targets or None


def resolve_target_layer_indices(sequential_targets: list[str] | None) -> list[int] | None:
    if sequential_targets is None:
        return None

    layer_indices: list[int] = []
    for target in sequential_targets:
        match = re.fullmatch(r"model\.layers\.(\d+)", target)
        if match is None:
            return None
        layer_indices.append(int(match.group(1)))

    return layer_indices or None


def default_output_dir(model_name: str, bits: int, group_size: int) -> str:
    base_name = Path(model_name.rstrip("/")).name
    return f"{base_name}-GPTQ-W{bits}A16-G{group_size}"


def main() -> None:
    args = parse_args()
    run_start = time.perf_counter()
    patch_partial_forward_offload()
    patch_sequential_dispatch_for_accelerate(args.force_sequential_redispatch)
    patch_quantized_forward_alignment()
    patch_embedding_forward_alignment()
    patch_linear_forward_alignment()
    patch_gpt_oss_rmsnorm_alignment()
    patch_gpt_oss_rotary_alignment()
    patch_gpt_oss_eager_attention_alignment()

    log_phase(
        "args parsed "
        f"model={args.model_name} dataset={args.dataset} text_column={args.text_column} "
        f"bits={args.bits} group_size={args.group_size} block_size={args.block_size} "
        f"dampening_frac={args.dampening_frac} actorder={args.actorder} "
        f"offload_hessians={args.offload_hessians} nsamples={args.num_samples} "
        f"max_length={args.max_length} mxfp4_dequantize={args.mxfp4_dequantize} "
        f"watchdog_seconds={args.watchdog_seconds} "
        f"bypass_divisibility_checks={args.bypass_divisibility_checks} "
        f"model_load_device_map={args.model_load_device_map} "
        f"force_sequential_redispatch={args.force_sequential_redispatch} "
        f"gpt_oss_conversion_targets={args.gpt_oss_conversion_targets} "
        f"convert_only_sequential_targets={args.convert_only_sequential_targets} "
        f"skip_save={args.skip_save} "
        f"stop_after_first_propagation={args.stop_after_first_propagation} "
        f"max_sequential_subgraphs={args.max_sequential_subgraphs}"
    )

    if args.model_load_device_map == "auto_offload" and not args.force_sequential_redispatch:
        log_phase(
            "accelerate auto_offload is enabled with sequential redispatch disabled; "
            "GPTQ compression will likely execute on CPU"
        )

    model_kwargs = build_model_load_kwargs(args)
    with timed_phase("load model"):
        with watchdog("load model", args.watchdog_seconds):
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                **model_kwargs,
            )
    if args.model_load_device_map == "auto_offload" and args.mxfp4_dequantize:
        model._llmc_skip_from_accelerate = True
        log_phase("marked accelerate-managed MXFP4 model to skip from_accelerate conversion")
    if args.stop_after_first_propagation:
        model._llmc_stop_after_first_propagation = True
        log_phase("configured sequential pipeline to stop after first propagation")
    if args.max_sequential_subgraphs is not None:
        if args.max_sequential_subgraphs <= 0:
            raise ValueError("max_sequential_subgraphs must be >= 1 when provided")
        model._llmc_max_sequential_subgraphs = args.max_sequential_subgraphs
        if args.max_sequential_subgraphs > 1:
            model._llmc_skip_unmaterializable_expert_layers = True
        log_phase(
            "configured sequential pipeline subgraph limit "
            f"max_sequential_subgraphs={args.max_sequential_subgraphs}"
        )
    if args.force_sequential_redispatch and hasattr(torch, "xpu") and torch.xpu.is_available():
        xpu_device = torch.device("xpu:0")
        model._llmc_sequential_onload_device = xpu_device
        model._llmc_subgraph_input_device = xpu_device
        log_phase("forcing sequential cache onload and subgraph inputs onto xpu:0 for XPU runs")
    log_model_quantization_config(model)

    first_experts = model.model.layers[0].mlp.experts
    log_phase(
        "expert tensor summary "
        f"gate_up_proj_type={type(first_experts.gate_up_proj).__name__} "
        f"down_proj_type={type(first_experts.down_proj).__name__}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    sequential_targets = resolve_sequential_targets(args.sequential_targets)
    conversion_targets = resolve_sequential_targets(args.gpt_oss_conversion_targets)
    if (
        args.max_sequential_subgraphs is not None
        and args.max_sequential_subgraphs > 1
        and args.convert_only_sequential_targets
        and conversion_targets is None
    ):
        log_phase(
            "disabling convert_only_sequential_targets because multi-subgraph "
            "smoke runs need downstream GPT-OSS experts converted too"
        )
        args.convert_only_sequential_targets = False

    target_layer_indices = None
    if conversion_targets is not None:
        target_layer_indices = resolve_target_layer_indices(conversion_targets)
        if target_layer_indices is None:
            log_phase(
                "gpt_oss_conversion_targets requested, but targets could not be "
                "mapped to exact model.layers.N values; converting all layers"
            )
        else:
            log_phase(f"converting GPT-OSS expert layers {target_layer_indices}")
    elif args.convert_only_sequential_targets:
        target_layer_indices = resolve_target_layer_indices(sequential_targets)
        if target_layer_indices is None:
            log_phase(
                "convert_only_sequential_targets requested, but sequential_targets "
                "could not be mapped to exact model.layers.N targets; converting all layers"
            )
        else:
            log_phase(f"converting only GPT-OSS expert layers {target_layer_indices}")

    with timed_phase("convert GPT-OSS experts for quantization"):
        with watchdog("convert GPT-OSS experts", args.watchdog_seconds):
            convert_model_for_quantization_gptoss(
                model,
                target_layer_indices=target_layer_indices,
            )

    dataset, actual_samples = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        text_column=args.text_column,
        max_length=args.max_length,
        num_samples=args.num_samples,
    )

    effective_group_size = resolve_effective_group_size(model, args.group_size)
    recipe = build_recipe(args, effective_group_size)
    output_dir = args.output_dir or default_output_dir(
        args.model_name, args.bits, effective_group_size
    )

    if sequential_targets is not None:
        log_phase(f"using sequential_targets={sequential_targets}")

    log_phase("starting GPTQ oneshot with sequential onloading")
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=args.max_length,
        num_calibration_samples=actual_samples,
        shuffle_calibration_samples=False,
        pipeline="sequential",
        sequential_targets=sequential_targets,
    )

    if args.skip_save:
        log_phase("skipping save_pretrained for this smoke-test run")
    else:
        log_phase(f"saving compressed model to {output_dir}")
        model.save_pretrained(output_dir, save_compressed=True)
        tokenizer.save_pretrained(output_dir)
    log_phase(f"run complete total_elapsed_seconds={time.perf_counter() - run_start:.2f}")


if __name__ == "__main__":
    main()