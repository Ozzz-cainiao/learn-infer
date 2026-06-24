from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DeviceName = Literal["auto", "cpu", "mps", "cuda"]

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_PROMPT = "用三句话解释大模型推理需要哪些组件。"


@dataclass(frozen=True, slots=True)
class RunConfig:
    model_id: str
    device: DeviceName
    prompt: str
    max_new_tokens: int


@dataclass(frozen=True, slots=True)
class InferenceMetrics:
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    tokens_per_second: float


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    return RunConfig(
        model_id=args.model_id,
        device=args.device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )


def resolve_device(requested: DeviceName) -> torch.device:
    match requested:
        case "cpu":
            return torch.device("cpu")
        case "mps":
            return torch.device("mps")
        case "cuda":
            return torch.device("cuda")
        case "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")


def dtype_for(device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return torch.float16


def main() -> None:
    config = parse_args()
    device = resolve_device(config.device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        dtype=dtype_for(device),
    ).to(device)
    model.eval()

    inputs = tokenizer(config.prompt, return_tensors="pt").to(device)
    input_tokens = int(inputs.input_ids.shape[-1])

    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
        )
    elapsed = time.perf_counter() - start

    output_tokens = int(output_ids.shape[-1] - input_tokens)
    metrics = InferenceMetrics(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        elapsed_seconds=elapsed,
        tokens_per_second=output_tokens / elapsed,
    )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    write_line(f"model={config.model_id}")
    write_line(f"device={device.type}")
    write_line(f"input_tokens={metrics.input_tokens}")
    write_line(f"output_tokens={metrics.output_tokens}")
    write_line(f"elapsed_seconds={metrics.elapsed_seconds:.3f}")
    write_line(f"tokens_per_second={metrics.tokens_per_second:.2f}")
    write_line("")
    write_line(text)


def write_line(text: str) -> None:
    _ = sys.stdout.write(f"{text}\n")


if __name__ == "__main__":
    main()
