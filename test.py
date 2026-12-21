import argparse
import json
import math
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from phonemizer import phonemize as _phonemize


# ============================================================
# PATHS AND DEFAULTS
# ============================================================

ROOT = Path(__file__).resolve().parent

CONFIG_FILE = ROOT / "config.json"
VOCAB_FILE = ROOT / "vocab.json"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

DEFAULT_THREADS = 2
DEFAULT_SPEED = 1.0


# ============================================================
# PHONEME NORMALIZATION
# ============================================================

FOLD = {
    "\u032a": "",
    "\u0329": "",
    "\u030d": "",
    "\u032f": "",
    "\u026d": "l",
    "\u026b": "l",
    "\u0275": "ø",
    "\u03b5": "ɛ",
    "\u0005": "",
    "\u0006": "",
    "\u0007": "",
    "\u0008": "",
    "{": "",
    "}": "",
    "[": "",
    "]": "",
    "¿": "",
    "¡": "",
    "\u202f": " ",
}


# ============================================================
# CONFIGURATION
# ============================================================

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
            f"Unsupported language: {language}\n"
            f"Available: {list(config['languages'].keys())}"
        )

    lang_config = config["languages"][language]

    if model_type not in lang_config["model_files"]:
        raise ValueError(
            f"Unsupported model type: {model_type}\n"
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


# ============================================================
# PHONEMIZER
# ============================================================

def phonemize(text: str, language: str, english_frontend: str = "misaki") -> str:
    text = text.strip()

    if not text:
        raise ValueError("Input text is empty.")

    text = re.sub(r"[^\S\n]+", " ", text)

    if language == "en" and english_frontend == "misaki":
        try:
            from misaki import en

            g2p = en.G2P(trf=False)
            g2p_result = g2p(text)

            # Misaki returns (phonemes, tokens); keep only phonemes.
            result = (
                g2p_result[0]
                if isinstance(g2p_result, tuple)
                else g2p_result
            )
            result = str(result).strip()
        except Exception as exc:
            raise RuntimeError(
                "Misaki English phonemization failed.\n"
                "Install it in this Python environment with:\n"
                "python -m pip install misaki==0.7.4"
            ) from exc

    else:
        language_code = "en-us" if language == "en" else "hi"

        try:
            result = _phonemize(
                text,
                language=language_code,
                backend="espeak",
                strip=True,
                preserve_punctuation=True,
                with_stress=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "eSpeak phonemization failed.\n"
                "Make sure eSpeak NG and the Python phonemizer package "
                "are installed.\n"
                "Ubuntu: sudo apt install espeak-ng\n"
                "Python: python -m pip install phonemizer"
            ) from exc

    if not result:
        raise RuntimeError("The phonemizer returned empty output.")

    result = unicodedata.normalize("NFC", result)

    for source, replacement in FOLD.items():
        result = result.replace(source, replacement)

    return result


# ============================================================
# TEXT -> TOKEN IDS
# ============================================================

def text_to_tokens(
    text: str,
    language: str,
    vocab: dict,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    strict: bool = False,
    english_frontend: str = "misaki",
):
    phonemes = phonemize(text, language, english_frontend)

    print("\nPhonemes:")
    print(phonemes)

    tokens = [bos_id]
    unknown = []

    for char in phonemes:
        # Match the previous Kitten pipeline's punctuation handling.
        if char in "()":
            char = ","

        if char in vocab:
            token_id = int(vocab[char])

            if not 0 <= token_id < vocab_size:
                raise ValueError(
                    f"Invalid vocabulary ID {token_id} for {char!r}"
                )

            tokens.append(token_id)
        else:
            unknown.append(char)

    if unknown:
        unknown_text = "".join(sorted(set(unknown)))

        message = (
            f"Unknown phoneme characters skipped: {unknown_text!r}"
        )

        if strict:
            raise ValueError(message)

        print(f"\n[WARNING] {message}")

    if len(tokens) == 1:
        raise ValueError("No valid phoneme tokens were generated.")

    tokens.append(eos_id)

    return tokens


# ============================================================
# ONNX SESSION
# ============================================================

def create_session(model_path: Path, threads: int):
    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1

    options.enable_cpu_mem_arena = True
    options.enable_mem_pattern = True

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    print("\nONNX Runtime:")
    print(f"  Provider: {session.get_providers()[0]}")
    print(f"  Threads:  {threads}")

    print("\nModel inputs:")
    for item in session.get_inputs():
        print(f"  {item.name}: {item.shape}")

    print("\nModel outputs:")
    for item in session.get_outputs():
        print(f"  {item.name}: {item.shape}")

    return session


# ============================================================
# VOICE
# ============================================================

def load_voice(voice_path: Path, voice_name: str):
    with np.load(voice_path, allow_pickle=False) as voices:
        available = list(voices.files)

        if voice_name not in available:
            raise ValueError(
                f"Unknown voice: {voice_name}\n"
                f"Available voices: {available}"
            )

        voice = np.asarray(
            voices[voice_name],
            dtype=np.float32,
        )

    if voice.ndim < 2:
        raise ValueError(
            f"Unexpected voice embedding shape: {voice.shape}"
        )

    print(f"\nVoice: {voice_name}")
    print(f"Voice shape: {voice.shape}")

    return voice


# ============================================================
# AUDIO
# ============================================================

def normalize_audio(audio: np.ndarray):
    audio = np.asarray(audio, dtype=np.float32).squeeze()

    if audio.size == 0:
        raise RuntimeError("The model generated empty audio.")

    if not np.all(np.isfinite(audio)):
        raise RuntimeError("Generated audio contains NaN or infinity.")

    peak = float(np.max(np.abs(audio)))

    if peak > 1e-8:
        audio = (audio / peak) * 0.95

    return audio


# ============================================================
# SYNTHESIS
# ============================================================

def synthesize(args):
    total_start = time.perf_counter()

    settings = load_configuration(
        args.lang,
        args.model,
    )

    vocab = settings["vocab"]

    print("========================================")
    print("       KITTEN TTS 2 NANO - CPU")
    print("========================================")
    print(f"Language: {args.lang}")
    if args.lang == "en":
        print(f"English G2P: {args.english_frontend}")
    else:
        print("G2P:         eSpeak")
    print(f"Model:    {args.model}")
    print(f"ONNX:     {settings['model_path'].name}")
    print(f"Sample:   {settings['sample_rate']} Hz")
    print(f"Speed:    {args.speed}")

    voice = load_voice(
        settings["voice_path"],
        args.voice,
    )

    tokens = text_to_tokens(
        text=args.text,
        language=args.lang,
        vocab=vocab,
        bos_id=settings["bos_id"],
        eos_id=settings["eos_id"],
        vocab_size=settings["vocab_size"],
        strict=args.strict_phonemes,
        english_frontend=args.english_frontend,
    )

    print(f"\nToken count: {len(tokens)}")

    if len(tokens) > args.max_tokens:
        raise ValueError(
            f"Text is too long: {len(tokens)} tokens. "
            f"Maximum allowed: {args.max_tokens}"
        )

    input_ids = np.asarray(
        [tokens],
        dtype=np.int64,
    )

    # Kitten TTS 2 Nano selects the style row based on token length.
    style_index = min(
        len(tokens) - 1,
        voice.shape[0] - 1,
    )

    style = voice[style_index:style_index + 1]

    speed = np.asarray(
        [args.speed],
        dtype=np.float32,
    )

    session = create_session(
        settings["model_path"],
        args.threads,
    )

    input_names = {
        item.name for item in session.get_inputs()
    }

    required_inputs = {"input_ids", "style", "speed"}
    missing = required_inputs - input_names

    if missing:
        raise RuntimeError(
            f"Unexpected model inputs. Missing: {sorted(missing)}"
        )

    feed = {
        "input_ids": input_ids,
        "style": style,
        "speed": speed,
    }

    print("\nRunning inference...")

    inference_start = time.perf_counter()

    output_names = [
        item.name for item in session.get_outputs()
    ]

    output_values = session.run(None, feed)

    inference_time = time.perf_counter() - inference_start

    outputs = dict(zip(output_names, output_values))

    waveform_name = next(
        (
            name for name in output_names
            if "waveform" in name.lower()
        ),
        None,
    )

    if waveform_name is None:
        raise RuntimeError(
            f"Could not identify waveform output. "
            f"Available outputs: {output_names}"
        )

    audio = normalize_audio(outputs[waveform_name])

    duration = len(audio) / settings["sample_rate"]

    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sf.write(
        str(output_path),
        audio,
        settings["sample_rate"],
        subtype="PCM_16",
    )

    total_time = time.perf_counter() - total_start

    rtf = inference_time / duration
    
    print("\n========================================")
    print("               COMPLETE")
    print("========================================")
    print(f"Saved:           {output_path}")
    print(f"Audio:           {duration:.2f}s")
    print(f"Inference:       {inference_time:.2f}s")
    print(f"Total:           {total_time:.2f}s")
    print(f"Inference RTF:   {rtf:.3f}")
    print(f"Inference speed: {1 / rtf:.2f}x realtime")
    print(f"Realtime speed:  {duration / max(total_time, 1e-8):.2f}x")
    print("========================================")


# ============================================================
# CLI
# ============================================================

def positive_int(value):
    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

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
        help="English G2P frontend (default: misaki); Hindi always uses eSpeak",
    )

    parser.add_argument(
        "--model",
        choices=["int4", "int8"],
        default="int4",
        help="Quantized model (default: int4)",
    )

    parser.add_argument(
        "--voice",
        default="max",
        help="Voice name",
    )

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

    parser.add_argument(
        "--text",
        default=None,
        help="Text to synthesize",
    )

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
