"""Paths, defaults, phoneme normalization, and model configuration."""

import json
from pathlib import Path

# This file lives in backend/, while config.json, vocab.json, and models/
# live in the project root.
ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config.json"
VOCAB_FILE = ROOT / "vocab.json"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

DEFAULT_THREADS = 2
DEFAULT_SPEED = 1.0

FOLD = {
    "\\u032a": "",
    "\\u0329": "",
    "\\u030d": "",
    "\\u032f": "",
    "\\u026d": "l",
    "\\u026b": "l",
    "\\u0275": "ø",
    "\\u03b5": "ɛ",
    "\\u0005": "",
    "\\u0006": "",
    "\\u0007": "",
    "\\u0008": "",
    "{": "",
    "}": "",
    "[": "",
    "]": "",
    "¿": "",
    "¡": "",
    "\\u202f": " ",
}


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_configuration(language: str, model_type: str):
    config = load_json(CONFIG_FILE)
    vocab = load_json(VOCAB_FILE)

    if language not in config["languages"]:
        raise ValueError(
            f"Unsupported language: {language}\\n"
            f"Available: {list(config['languages'].keys())}"
        )

    lang_config = config["languages"][language]

    if model_type not in lang_config["model_files"]:
        raise ValueError(
            f"Unsupported model type: {model_type}\\n"
            f"Available: {list(lang_config['model_files'].keys())}"
        )

    model_name = lang_config["model"]
    model_config = config["models"][model_name]
    albert = model_config["architecture"]["albert"]

    model_path = (
        MODELS_DIR
        / language
        / model_type
        / lang_config["model_files"][model_type]
    )
    voice_path = MODELS_DIR / language / lang_config["voices"]

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    if not voice_path.is_file():
        raise FileNotFoundError(f"Voice file not found: {voice_path}")

    return {
        "config": config,
        "vocab": vocab,
        "language_config": lang_config,
        "model_config": model_config,
        "model_path": model_path,
        "voice_path": voice_path,
        "bos_id": int(albert["bos_token_id"]),
        "eos_id": int(albert["eos_token_id"]),
        "pad_id": int(albert["pad_token_id"]),
        "vocab_size": int(albert["vocab_size"]),
        "sample_rate": int(config.get("sample_rate", 24000)),
    }
