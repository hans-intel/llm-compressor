import argparse
import contextlib
import faulthandler
import functools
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
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.awq.mappings import AWQMapping

DEFAULT_IGNORE = [
    "lm_head",
    "re:.*router.*",
    "re:.*self_attn.*",
    "re:.*mlp.gate$",
]

GPT_OSS_AWQ_MAPPINGS = [
    AWQMapping(
        "re:.*post_attention_layernorm$",
        ["re:.*mlp.experts.*.gate_proj$", "re:.*mlp.experts.*.up_proj$"],
    ),
    AWQMapping("re:.*up_proj$", ["re:.*down_proj$"]),
]


def log_phase(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[llmc_gpt_oss_awq] {timestamp} {message}", file=sys.stderr, flush=True)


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
        description="Quantize GPT-OSS with llm-compressor AWQ on a single accelerator"
    )
    parser.add_argument("--model_name", required=True, help="Model path or Hugging Face model id")
    parser.add_argument("--dataset", required=True, help="Calibration dataset path (.parquet or pickle)")
    parser.add_argument("--text_column", default="text_input", help="Text column in the calibration dataframe")
    parser.add_argument("--bits", default=4, type=int, help="Weight quantization bit-width")
    parser.add_argument("--group_size", default=128, type=int, help="Weight group size")
    parser.add_argument("--num_samples", default=128, type=int, help="Number of calibration samples")
    parser.add_argument("--max_length", default=512, type=int, help="Maximum calibration sequence length")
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
        "--watchdog_seconds",
        default=60,
        type=int,
        help="Emit Python stack dumps if model load or expert conversion stalls",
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
        bypass_divisibility_checks=False,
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
    else:
        model_kwargs["device_map"] = "auto"
        if args.max_cpu_memory is not None:
            model_kwargs["max_memory"] = {"cpu": args.max_cpu_memory}
        elif args.model_load_device_map == "auto_offload":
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


def build_recipe(args: argparse.Namespace) -> AWQModifier:
    return AWQModifier(
        targets="Linear",
        ignore=DEFAULT_IGNORE,
        mappings=GPT_OSS_AWQ_MAPPINGS,
        duo_scaling="both",
        bypass_divisibility_checks=args.bypass_divisibility_checks,
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=args.bits,
                    type="int",
                    symmetric=True,
                    strategy="group",
                    group_size=args.group_size,
                ),
            )
        },
    )


def default_output_dir(model_name: str, bits: int, group_size: int) -> str:
    base_name = Path(model_name.rstrip("/")).name
    return f"{base_name}-AWQ-W{bits}A16-G{group_size}"


def main() -> None:
    args = parse_args()
    run_start = time.perf_counter()
    patch_partial_forward_offload()
    patch_sequential_dispatch_for_accelerate()

    log_phase(
        "args parsed "
        f"model={args.model_name} dataset={args.dataset} text_column={args.text_column} "
        f"bits={args.bits} group_size={args.group_size} nsamples={args.num_samples} "
        f"max_length={args.max_length} mxfp4_dequantize={args.mxfp4_dequantize} "
        f"watchdog_seconds={args.watchdog_seconds} "
        f"bypass_divisibility_checks={args.bypass_divisibility_checks} "
        f"model_load_device_map={args.model_load_device_map}"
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
    log_model_quantization_config(model)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    with timed_phase("convert GPT-OSS experts for quantization"):
        with watchdog("convert GPT-OSS experts", args.watchdog_seconds):
            convert_model_for_quantization_gptoss(model)

    dataset, actual_samples = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        text_column=args.text_column,
        max_length=args.max_length,
        num_samples=args.num_samples,
    )

    recipe = build_recipe(args)
    output_dir = args.output_dir or default_output_dir(
        args.model_name, args.bits, args.group_size
    )

    log_phase("starting AWQ oneshot with sequential onloading")
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=args.max_length,
        num_calibration_samples=actual_samples,
        shuffle_calibration_samples=False,
        pipeline="sequential",
    )

    log_phase(f"saving compressed model to {output_dir}")
    model.save_pretrained(output_dir, save_compressed=True)
    tokenizer.save_pretrained(output_dir)
    log_phase(f"run complete total_elapsed_seconds={time.perf_counter() - run_start:.2f}")


if __name__ == "__main__":
    main()