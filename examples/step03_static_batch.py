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
DEFAULT_PROMPTS = (
    "用一句话解释 KV cache。",
    "用一句话解释静态 batch。",
)
DEFAULT_NEW_TOKENS = (1, 99)


@dataclass(frozen=True, slots=True)
class RunConfig:
    model_id: str
    device: DeviceName
    prompts: tuple[str, ...]
    requested_new_tokens: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BatchMetrics:
    batch_size: int
    useful_tokens: int
    scheduled_slots: int
    wasted_slots: int
    efficiency: float
    elapsed_seconds: float
    useful_tokens_per_second: float
    scheduled_slots_per_second: float


class BatchConfigError(ValueError):
    pass


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS))
    parser.add_argument(
        "--new-tokens",
        default=",".join(str(token_count) for token_count in DEFAULT_NEW_TOKENS),
    )
    args = parser.parse_args()
    prompts = tuple(args.prompts)
    requested_new_tokens = parse_new_tokens(args.new_tokens)
    if len(prompts) != len(requested_new_tokens):
        raise BatchConfigError
    return RunConfig(
        model_id=args.model_id,
        device=args.device,
        prompts=prompts,
        requested_new_tokens=requested_new_tokens,
    )


def parse_new_tokens(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(","))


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


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    config = parse_args()
    device = resolve_device(config.device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        dtype=dtype_for(device),
    ).to(device)
    model.eval()

    inputs = tokenizer(
        list(config.prompts),
        padding=True,
        return_tensors="pt",
    ).to(device)
    max_new_tokens = max(config.requested_new_tokens)

    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    synchronize(device)
    elapsed = time.perf_counter() - start

    useful_tokens = sum(config.requested_new_tokens)
    scheduled_slots = len(config.prompts) * max_new_tokens
    metrics = BatchMetrics(
        batch_size=len(config.prompts),
        useful_tokens=useful_tokens,
        scheduled_slots=scheduled_slots,
        wasted_slots=scheduled_slots - useful_tokens,
        efficiency=useful_tokens / scheduled_slots,
        elapsed_seconds=elapsed,
        useful_tokens_per_second=useful_tokens / elapsed,
        scheduled_slots_per_second=scheduled_slots / elapsed,
    )

    write_line(f"model={config.model_id}")
    write_line(f"device={device.type}")
    write_line(f"batch_size={metrics.batch_size}")
    write_line(f"requested_new_tokens={config.requested_new_tokens}")
    write_line(f"scheduled_slots={metrics.scheduled_slots}")
    write_line(f"useful_tokens={metrics.useful_tokens}")
    write_line(f"wasted_slots={metrics.wasted_slots}")
    write_line(f"efficiency={metrics.efficiency:.3f}")
    write_line(f"elapsed_seconds={metrics.elapsed_seconds:.3f}")
    write_line(f"useful_tokens_per_second={metrics.useful_tokens_per_second:.2f}")
    write_line(f"scheduled_slots_per_second={metrics.scheduled_slots_per_second:.2f}")
    write_line("")
    write_outputs(tokenizer, output_ids, config.requested_new_tokens)


def write_outputs(
    tokenizer: AutoTokenizer, output_ids: torch.Tensor, limits: tuple[int, ...]
) -> None:
    for index, limit in enumerate(limits):
        decoded = tokenizer.decode(output_ids[index][-limit:], skip_special_tokens=True)
        write_line(f"[request {index}] {decoded}")


def write_line(text: str) -> None:
    _ = sys.stdout.write(f"{text}\n")


if __name__ == "__main__":
    main()
