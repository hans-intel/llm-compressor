import contextlib
import argparse
import faulthandler
import functools
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import torch
from compressed_tensors.offload.convert import from_accelerate
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from datasets import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modeling.gpt_oss import convert_model_for_quantization_gptoss
from llmcompressor.modifiers.autoround import AutoRoundModifier


DEFAULT_IGNORE = [
    "lm_head",
    "re:.*router.*",
    "re:.*self_attn.*",
    "re:.*mlp.gate$",
]


def log_phase(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[llmc_gpt_oss] {timestamp} {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def timed_phase(name: str):
    start = time.perf_counter()
    log_phase(f"{name} start")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log_phase(f"{name} done elapsed_seconds={elapsed:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize GPT-OSS with llm-compressor AutoRound")
    parser.add_argument("--model_name", required=True, help="Model path or Hugging Face model id")
    parser.add_argument("--dataset", required=True, help="Calibration dataset path (.parquet or pickle)")
    parser.add_argument("--text_column", default="text_input", help="Text column in the calibration dataframe")
    parser.add_argument("--bits", default=4, type=int, help="Weight quantization bit-width")
    parser.add_argument("--group_size", default=128, type=int, help="Weight group size")
    parser.add_argument("--num_samples", default=128, type=int, help="Number of calibration samples")
    parser.add_argument("--iters", default=200, type=int, help="AutoRound tuning iterations")
    parser.add_argument("--batch_size", default=1, type=int, help="Calibration batch size")
    parser.add_argument("--max_length", default=2048, type=int, help="Maximum calibration sequence length")
    parser.add_argument("--lr", default=None, type=float, help="Optional AutoRound learning rate")
    parser.add_argument("--device_ids", default=None, help="Optional AutoRound device map, for example '0,1'")
    parser.add_argument("--output_dir", default=None, help="Output directory for the quantized model")
    parser.add_argument(
        "--model_load_device_map",
        default="auto_offload",
        help="Model load device_map. Use 'auto_offload' for large-model sequential quantization.",
    )
    parser.add_argument(
        "--offload_folder",
        default=None,
        help="Directory for disk offloading when model_load_device_map=auto_offload",
    )
    parser.add_argument(
        "--max_cpu_memory",
        default=None,
        help="Optional max CPU memory budget passed to from_pretrained, for example '500GiB'",
    )
    parser.add_argument(
        "--pipeline",
        default="sequential",
        choices=["basic", "datafree", "sequential", "independent"],
        help="llm-compressor oneshot pipeline",
    )
    parser.add_argument(
        "--sequential_offload_device",
        default="cpu",
        help="Activation offload device for the sequential pipeline",
    )
    parser.add_argument(
        "--load_watchdog_seconds",
        default=60,
        type=int,
        help="Emit periodic Python stack dumps if model loading stalls",
    )
    parser.add_argument(
        "--dequantize_mxfp4_at_load",
        dest="dequantize_mxfp4_at_load",
        action="store_true",
        help="Request transformers to dequantize MXFP4 weights during model load",
    )
    parser.add_argument(
        "--no_dequantize_mxfp4_at_load",
        dest="dequantize_mxfp4_at_load",
        action="store_false",
        help="Keep MXFP4 runtime-packed weights during model load",
    )
    parser.set_defaults(dequantize_mxfp4_at_load=True)
    parser.add_argument("--sym", dest="sym", action="store_true", help="Use symmetric weight quantization")
    parser.add_argument("--asym", dest="sym", action="store_false", help="Use asymmetric weight quantization")
    parser.set_defaults(sym=True)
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
    parser.set_defaults(trust_remote_code=True)
    parser.add_argument(
        "--disable_torch_compile",
        action="store_true",
        help="Disable torch.compile acceleration during AutoRound tuning",
    )
    parser.add_argument(
        "--moe_calibrate_all_experts",
        action="store_true",
        help="Calibrate all experts instead of only routed experts",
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
    parser.set_defaults(bypass_divisibility_checks=True)
    return parser.parse_args()


def load_dataframe(dataset_path: str) -> pd.DataFrame:
    if dataset_path.endswith(".parquet"):
        return pd.read_parquet(dataset_path)
    return pd.read_pickle(dataset_path)  # nosec B301


def build_calibration_dataset(
    tokenizer: AutoTokenizer,
    dataset_path: str,
    text_column: str,
    max_length: int,
    num_samples: int,
) -> tuple[Dataset, int]:
    with timed_phase(f"load dataset path={dataset_path}"):
        dataframe = load_dataframe(dataset_path)
    if text_column not in dataframe.columns:
        available = ", ".join(map(str, dataframe.columns.tolist()))
        raise ValueError(f"Missing text column '{text_column}'. Available columns: {available}")

    texts = dataframe[text_column].dropna().astype(str).tolist()[:num_samples]
    if not texts:
        raise ValueError("Calibration dataset is empty after filtering null rows")

    input_ids = []
    attention_masks = []
    total = len(texts)

    with timed_phase(f"tokenize calibration data samples={total} max_length={max_length}"):
        for index, text in enumerate(texts, start=1):
            encoded = tokenizer(
                text,
                padding="max_length",
                max_length=max_length,
                truncation=True,
            )
            input_ids.append(encoded["input_ids"])
            attention_masks.append(encoded["attention_mask"])

            if index == 1 or index % 16 == 0 or index == total:
                log_phase(f"tokenized_samples={index}/{total}")

    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": attention_masks}), total


def build_recipe(args: argparse.Namespace) -> AutoRoundModifier:
    return AutoRoundModifier(
        ignore=DEFAULT_IGNORE,
        iters=args.iters,
        batch_size=args.batch_size,
        lr=args.lr,
        enable_torch_compile=not args.disable_torch_compile,
        device_ids=args.device_ids,
        bypass_divisibility_checks=args.bypass_divisibility_checks,
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=args.bits,
                    type="int",
                    symmetric=args.sym,
                    strategy="group",
                    group_size=args.group_size,
                ),
            )
        },
    )


def default_output_dir(model_name: str, bits: int, group_size: int) -> str:
    base_name = Path(model_name.rstrip("/")).name
    return f"{base_name}-W{bits}A16-G{group_size}-AutoRound-LLMC"


def patch_partial_forward_offload() -> None:
    try:
        import compressed_tensors.offload.dispatch as ct_offload_dispatch
        import compressed_tensors.offload.module as ct_offload_module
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
            if not OffloadCache.onloading_disabled and isinstance(
                module._parameters, OffloadCache
            ):
                current_onload_device = module._parameters.onload_device
                args = send_tensors(args, device=current_onload_device)
                kwargs = send_tensors(kwargs, device=current_onload_device)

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


def patch_sequential_dispatch_for_accelerate() -> None:
    try:
        import llmcompressor.pipelines.sequential.helpers as seq_helpers
        import llmcompressor.pipelines.sequential.pipeline as seq_pipeline
    except ImportError:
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


def patch_autoround_wrapper_device_alignment() -> None:
    try:
        import auto_round.wrapper as ar_wrapper
    except ImportError:
        return

    if getattr(ar_wrapper, "_llmc_wrapper_device_patch", False):
        return

    original_qdq_weight = ar_wrapper.WrapperLinear._qdq_weight
    original_forward = ar_wrapper.WrapperLinear.forward

    def patched_qdq_weight(self, value, min_scale, max_scale):
        if self.orig_layer.bits >= 16:
            return self.orig_layer.weight, None, None

        weight = self.orig_layer.weight
        if weight.device.type == "meta":
            weight = self.orig_layer.get_weight().to(self.device)

        target_device = weight.device

        def move_tensor(tensor):
            if isinstance(tensor, torch.Tensor) and tensor.device != target_device:
                return tensor.to(target_device)
            return tensor

        value = move_tensor(value)
        min_scale = move_tensor(min_scale)
        max_scale = move_tensor(max_scale)
        self.weight_min = move_tensor(getattr(self, "weight_min", None))
        self.weight_max = move_tensor(getattr(self, "weight_max", None))
        if hasattr(self.orig_layer, "imatrix"):
            self.orig_layer.imatrix = move_tensor(self.orig_layer.imatrix)
        if getattr(self, "weight_global_scale", None) is not None:
            self.weight_global_scale = move_tensor(self.weight_global_scale)
        if getattr(self, "device", None) != target_device:
            self.device = target_device

        return original_qdq_weight(self, value, min_scale, max_scale)

    def patched_forward(self, x):
        x = x.to(self.device)
        weight_q, *_ = self._qdq_weight(self.value, self.min_scale, self.max_scale)

        if self.enable_act_quant:
            act_max = self.orig_layer.act_max if hasattr(self.orig_layer, "act_max") else None
            x, _, _ = self._qdq_act(x, act_max_scale=self.act_max_scale, act_max=act_max)

        target_device = weight_q.device
        if x.device != target_device:
            x = x.to(target_device)

        bias = self.orig_layer.bias
        if bias is not None and bias.device.type == "meta":
            bias = self.orig_layer.get_bias().to(target_device)
        elif isinstance(bias, torch.Tensor) and bias.device != target_device:
            bias = bias.to(target_device)

        if self.enable_norm_bias_tuning:
            if getattr(self, "bias_v", None) is not None and self.bias_v.device != target_device:
                self.bias_v = self.bias_v.to(target_device)
            bias, _, _ = self._qdq_bias(bias, self.bias_v)

        if getattr(self, "output_device", None) != target_device:
            self.output_device = target_device

        return self.orig_forward(x, weight_q, bias).to(self.output_device)

    ar_wrapper.WrapperLinear._qdq_weight = patched_qdq_weight
    ar_wrapper.WrapperLinear.forward = patched_forward
    ar_wrapper._llmc_wrapper_device_patch = True
    log_phase("patched AutoRound wrapper to align fake-quant tensors with materialized weight device")


def patch_gpt_oss_attention_sink_device() -> None:
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss as gpt_oss_modeling
    except ImportError:
        return

    if getattr(gpt_oss_modeling, "_llmc_attention_sink_patch", False):
        return

    def patched_eager_attention_forward(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float | int = 0.0,
        **kwargs,
    ):
        key_states = gpt_oss_modeling.repeat_kv(key, module.num_key_value_groups)
        value_states = gpt_oss_modeling.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        sinks = module.sinks.to(query.device)
        sinks = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        combined_logits = torch.cat([attn_weights, sinks], dim=-1)
        combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
        probs = torch.nn.functional.softmax(combined_logits, dim=-1, dtype=combined_logits.dtype)
        scores = probs[..., :-1]
        attn_weights = torch.nn.functional.dropout(scores, p=dropout, training=module.training).to(value_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    gpt_oss_modeling.eager_attention_forward = patched_eager_attention_forward
    gpt_oss_modeling._llmc_attention_sink_patch = True
    log_phase("patched GPT-OSS eager attention to align sinks with query device")


def install_gpt_oss_tensor_device_hooks(model: torch.nn.Module) -> None:
    if getattr(model, "_llmc_gpt_oss_tensor_device_hooks", False):
        return

    def find_tensor_device(value):
        if isinstance(value, torch.Tensor):
            return value.device
        if isinstance(value, (list, tuple)):
            for item in value:
                device = find_tensor_device(item)
                if device is not None:
                    return device
        if isinstance(value, dict):
            for item in value.values():
                device = find_tensor_device(item)
                if device is not None:
                    return device
        return None

    def align_module_tensors(module: torch.nn.Module, args, kwargs):
        target_device = find_tensor_device(args)
        if target_device is None:
            target_device = find_tensor_device(kwargs)
        if target_device is None:
            return

        for name, value in vars(module).items():
            if name.startswith("_"):
                continue
            if isinstance(value, torch.nn.Parameter):
                continue
            if isinstance(value, torch.Tensor) and value.device != target_device:
                setattr(module, name, value.to(target_device))

        for name, value in module._buffers.items():
            if isinstance(value, torch.Tensor) and value.device != target_device:
                module._buffers[name] = value.to(target_device)

    hook_count = 0
    for module in model.modules():
        module_name = type(module).__module__
        if "gpt_oss" not in module_name:
            continue
        module.register_forward_pre_hook(align_module_tensors, with_kwargs=True)
        hook_count += 1

    model._llmc_gpt_oss_tensor_device_hooks = True
    log_phase(f"installed GPT-OSS tensor device hooks on modules={hook_count}")


@contextlib.contextmanager
def patched_auto_model_offload(
    *,
    extra_cpu_mem: int = int(5e9),
    convert_to_compressed_tensors: bool = True,
):
    original_from_pretrained = AutoModelForCausalLM.from_pretrained

    def from_pretrained(*args, **kwargs):
        kwargs.setdefault("device_map", None)

        if kwargs["device_map"] == "auto_offload":
            kwargs["device_map"] = "auto"
            if "max_memory" not in kwargs:
                kwargs["max_memory"] = {
                    "cpu": int(psutil.virtual_memory().available - extra_cpu_mem)
                }

        model = original_from_pretrained(*args, **kwargs)
        if convert_to_compressed_tensors:
            from_accelerate(model)
        return model

    try:
        AutoModelForCausalLM.from_pretrained = from_pretrained
        yield
    finally:
        AutoModelForCausalLM.from_pretrained = original_from_pretrained


def build_model_load_kwargs(args: argparse.Namespace) -> dict:
    config = AutoConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    quantization_config = getattr(config, "quantization_config", None)
    if args.dequantize_mxfp4_at_load and quantization_config is not None:
        quant_method = getattr(quantization_config, "quant_method", None)
        if quant_method is None and isinstance(quantization_config, dict):
            quant_method = quantization_config.get("quant_method")

        if quant_method == "mxfp4":
            log_phase("enabling MXFP4 dequantize=True during model load")
            if isinstance(quantization_config, dict):
                quantization_config["dequantize"] = True
            else:
                quantization_config.dequantize = True

    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": args.trust_remote_code,
        "config": config,
    }
    if args.model_load_device_map:
        model_kwargs["device_map"] = args.model_load_device_map
    if args.offload_folder:
        model_kwargs["offload_folder"] = args.offload_folder
    if args.max_cpu_memory:
        model_kwargs["max_memory"] = {"cpu": args.max_cpu_memory}
    return model_kwargs


@contextlib.contextmanager
def model_load_watchdog(seconds: int):
    enabled = seconds > 0
    if enabled:
        faulthandler.enable(file=sys.stderr)
        faulthandler.dump_traceback_later(seconds, repeat=True, file=sys.stderr)
        log_phase(f"model load watchdog enabled seconds={seconds}")
    try:
        yield
    finally:
        if enabled:
            faulthandler.cancel_dump_traceback_later()


def main() -> None:
    args = parse_args()
    run_start = time.perf_counter()
    patch_partial_forward_offload()
    patch_sequential_dispatch_for_accelerate()
    patch_autoround_wrapper_device_alignment()
    patch_gpt_oss_attention_sink_device()
    log_phase(
        "args parsed "
        f"model={args.model_name} dataset={args.dataset} text_column={args.text_column} "
        f"bits={args.bits} group_size={args.group_size} nsamples={args.num_samples} "
        f"iters={args.iters} batch_size={args.batch_size} max_length={args.max_length} "
        f"device_ids={args.device_ids} pipeline={args.pipeline} "
        f"model_load_device_map={args.model_load_device_map} "
        f"bypass_divisibility_checks={args.bypass_divisibility_checks}"
    )

    model_kwargs = build_model_load_kwargs(args)
    with timed_phase("load model"):
        with model_load_watchdog(args.load_watchdog_seconds):
            if args.model_load_device_map == "auto_offload":
                with patched_auto_model_offload(
                    convert_to_compressed_tensors=not args.dequantize_mxfp4_at_load,
                ):
                    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
            else:
                model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    if args.model_load_device_map == "auto_offload" and args.dequantize_mxfp4_at_load:
        model._llmc_skip_from_accelerate = True
    log_phase("model loaded")

    with timed_phase("load tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            trust_remote_code=args.trust_remote_code,
        )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    log_phase("tokenizer loaded")

    with timed_phase("convert GPT-OSS experts for quantization"):
        convert_model_for_quantization_gptoss(model)
    install_gpt_oss_tensor_device_hooks(model)
    log_phase("GPT-OSS conversion complete")

    dataset, actual_samples = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        text_column=args.text_column,
        max_length=args.max_length,
        num_samples=args.num_samples,
    )

    recipe = build_recipe(args)
    output_dir = args.output_dir or default_output_dir(args.model_name, args.bits, args.group_size)

    log_phase(f"starting oneshot output_dir={output_dir}")
    with timed_phase("oneshot"):
        oneshot(
            model=model,
            dataset=dataset,
            recipe=recipe,
            batch_size=args.batch_size,
            max_seq_length=args.max_length,
            num_calibration_samples=actual_samples,
            shuffle_calibration_samples=False,
            moe_calibrate_all_experts=args.moe_calibrate_all_experts,
            pipeline=args.pipeline,
            sequential_offload_device=args.sequential_offload_device,
        )
    log_phase("oneshot complete")

    with timed_phase(f"save compressed model to {output_dir}"):
        model.save_pretrained(output_dir, save_compressed=True)
        tokenizer.save_pretrained(output_dir)
    log_phase("save complete")
    log_phase(f"run complete total_elapsed_seconds={time.perf_counter() - run_start:.2f}")


if __name__ == "__main__":
    main()
