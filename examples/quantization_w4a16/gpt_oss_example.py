import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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
    parser.add_argument("--num_samples", default=128, type=int, help="Number of calibration samples")
    parser.add_argument("--max_length", default=512, type=int, help="Maximum calibration sequence length")
    parser.add_argument("--output_dir", default=None, help="Output directory for the quantized model")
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
    parser.set_defaults(trust_remote_code=True, mxfp4_dequantize=True)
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

    return {
        "config": config,
        "device_map": None,
        "dtype": torch.bfloat16,
        "trust_remote_code": args.trust_remote_code,
    }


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


def build_recipe(args: argparse.Namespace) -> GPTQModifier:
    scheme = f"W{args.bits}A16"
    return GPTQModifier(
        targets="Linear",
        scheme=scheme,
        ignore=DEFAULT_IGNORE,
    )


def default_output_dir(model_name: str, bits: int, group_size: int) -> str:
    base_name = Path(model_name.rstrip("/")).name
    return f"{base_name}-GPTQ-W{bits}A16-G{group_size}"


def main() -> None:
    args = parse_args()
    run_start = time.perf_counter()

    log_phase(
        "args parsed "
        f"model={args.model_name} dataset={args.dataset} text_column={args.text_column} "
        f"bits={args.bits} group_size={args.group_size} nsamples={args.num_samples} "
        f"max_length={args.max_length} mxfp4_dequantize={args.mxfp4_dequantize}"
    )

    log_phase("loading model on CPU for sequential single-XPU GPTQ")
    model_kwargs = build_model_load_kwargs(args)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **model_kwargs,
    )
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

    log_phase("converting GPT-OSS fused experts to LinearExperts")
    convert_model_for_quantization_gptoss(model)

    dataset, actual_samples = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        text_column=args.text_column,
        max_length=args.max_length,
        num_samples=args.num_samples,
    )

    recipe = build_recipe(args)
    output_dir = args.output_dir or default_output_dir(args.model_name, args.bits, args.group_size)

    log_phase("starting GPTQ oneshot with sequential onloading")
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