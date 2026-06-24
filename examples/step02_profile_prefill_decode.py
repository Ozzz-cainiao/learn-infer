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
DEFAULT_PROMPT = "用三句话解释 prefill 和 decode 的区别。"


@dataclass(frozen=True, slots=True)
class RunConfig:
    model_id: str
    device: DeviceName
    prompt: str
    max_new_tokens: int


@dataclass(frozen=True, slots=True)
class ProfileMetrics:
    input_tokens: int
    output_tokens: int
    prefill_seconds: float
    decode_seconds: float
    decode_tokens_per_second: float
    memory_mb: float | None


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


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()


def device_memory_mb(device: torch.device) -> float | None:
    match device.type:
        case "cuda":
            return torch.cuda.max_memory_allocated() / 1024 / 1024
        case "mps":
            return torch.mps.current_allocated_memory() / 1024 / 1024
        case _:
            return None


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
    generated = inputs.input_ids
    attention_mask = inputs.attention_mask

    synchronize(device)
    prefill_start = time.perf_counter()
    with torch.inference_mode():
        outputs = model(
            input_ids=generated,
            attention_mask=attention_mask,
            use_cache=True,
        )
    synchronize(device)
    prefill_seconds = time.perf_counter() - prefill_start

    past_key_values = outputs.past_key_values
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = torch.cat((generated, next_token), dim=-1)

    synchronize(device)
    decode_start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(config.max_new_tokens - 1):
            attention_mask = torch.cat(
                (attention_mask, torch.ones_like(next_token)),
                dim=-1,
            )
            outputs = model(
                input_ids=next_token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=-1)
    synchronize(device)
    decode_seconds = time.perf_counter() - decode_start

    metrics = ProfileMetrics(
        input_tokens=int(inputs.input_ids.shape[-1]),
        output_tokens=config.max_new_tokens,
        prefill_seconds=prefill_seconds,
        decode_seconds=decode_seconds,
        decode_tokens_per_second=config.max_new_tokens
        / (prefill_seconds + decode_seconds),
        memory_mb=device_memory_mb(device),
    )
    text = tokenizer.decode(generated[0], skip_special_tokens=True)

    write_line(f"model={config.model_id}")
    write_line(f"device={device.type}")
    write_line(f"input_tokens={metrics.input_tokens}")
    write_line(f"output_tokens={metrics.output_tokens}")
    write_line(f"prefill_seconds={metrics.prefill_seconds:.3f}")
    write_line(f"decode_seconds={metrics.decode_seconds:.3f}")
    write_line(f"tokens_per_second={metrics.decode_tokens_per_second:.2f}")
    if metrics.memory_mb is not None:
        write_line(f"device_memory_mb={metrics.memory_mb:.1f}")
    write_line("")
    write_line(text)


def write_line(text: str) -> None:
    _ = sys.stdout.write(f"{text}\n")


if __name__ == "__main__":
    main()
