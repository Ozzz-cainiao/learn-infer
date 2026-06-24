import sys
from typing import Final

GREETING: Final = "Hello from learn-infer!"

__all__ = ["GREETING", "main"]


def main() -> None:
    _ = sys.stdout.write(f"{GREETING}\n")
