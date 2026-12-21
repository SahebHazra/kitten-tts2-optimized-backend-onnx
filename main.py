"""CLI entry point for Kitten TTS 2 Nano CPU inference."""

import argparse
import math

from kitten_config import DEFAULT_SPEED, DEFAULT_THREADS
from tts_engine import synthesize


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be greater than zero.")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be a finite number greater than zero."
        )
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight Kitten TTS 2 Nano ONNX CPU inference"
    )
    parser.add_argument(
        "--lang",
        choices=["en", "hi"],
        default="en",
        help="Language (default: en)",
    )
    parser.add_argument(
        "--english-frontend",
        choices=["misaki", "espeak"],
        default="misaki",
        help=(
            "English frontend: Misaki first, with eSpeak used only for "
            "unresolved words; or use eSpeak for the whole text. Hindi uses eSpeak."
        ),
    )
    parser.add_argument(
        "--model",
        choices=["int4", "int8"],
        default="int4",
        help="Quantized model (default: int4)",
    )
    parser.add_argument("--voice", default="max", help="Voice name")
    parser.add_argument(
        "--speed",
        type=positive_float,
        default=DEFAULT_SPEED,
        help="Speech speed (default: 1.0)",
    )
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=DEFAULT_THREADS,
        help="ONNX CPU threads (default: 2)",
    )
    parser.add_argument("--text", default=None, help="Text to synthesize")
    parser.add_argument(
        "--output",
        default="output/output.wav",
        help="Output WAV path",
    )
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=510,
        help="Maximum phoneme token count",
    )
    parser.add_argument(
        "--strict-phonemes",
        action="store_true",
        help="Stop instead of skipping unknown phoneme characters",
    )

    args = parser.parse_args()
    if args.text is None:
        args.text = input("\nEnter text:\n> ")
    if not args.text.strip():
        parser.error("Text cannot be empty.")

    try:
        synthesize(args)
    except KeyboardInterrupt:
        print("\nCancelled.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
