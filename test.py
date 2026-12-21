import json
import time
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from misaki import en

# ================= CONFIG =================

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"

RATE = 24000
THREADS = 2

VOICES = {
    "en": [
        "eleanor", "martha", "serena", "iris", "grace",
        "edith", "otis", "vincent", "max", "danny"
    ],
    "hi": ["priya", "ananya", "arjun", "vikram"]
}

# ================= ARGUMENTS =================

parser = argparse.ArgumentParser(description="Kitten TTS 2 Nano ONNX")

parser.add_argument("--lang", choices=["en", "hi"], default="en")
parser.add_argument("--model", choices=["int4", "int8"], default="int4")
parser.add_argument("--voice", default="max")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--threads", type=int, default=2)
parser.add_argument("--text", required=True)
parser.add_argument("--output", default=None)

args = parser.parse_args()

LANG = args.lang
MODEL = args.model
VOICE = args.voice
SPEED = args.speed

if VOICE not in VOICES[LANG]:
    raise ValueError(
        f"Invalid voice '{VOICE}' for {LANG}. "
        f"Available: {VOICES[LANG]}"
    )

# ================= ASSET PATHS =================

MODEL_FILE = (
    MODELS / LANG / MODEL /
    (
        f"kitten_tts_2_nano_{LANG}_int4.onnx"
        if MODEL == "int4"
        else f"kitten_tts_2_nano_{LANG}.onnx"
    )
)

VOICE_FILE = MODELS / LANG / f"voices_{LANG}.npz"
VOCAB_FILE = ROOT / "vocab.json"

for path in [MODEL_FILE, VOICE_FILE, VOCAB_FILE]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset: {path}")

OUTPUT.mkdir(parents=True, exist_ok=True)

OUT_FILE = Path(args.output) if args.output else (
    OUTPUT / f"kitten_{LANG}_{MODEL}_{VOICE}.wav"
)

# ================= VOCABULARY =================

with open(VOCAB_FILE, encoding="utf-8") as f:
    vocab = json.load(f)

# ================= VOICE =================

with np.load(VOICE_FILE) as f:
    if VOICE not in f.files:
        raise ValueError(f"Voice unavailable. Found: {f.files}")

    voice = f[VOICE].copy()

# ================= PHONEMIZATION =================

if LANG == "en":
    g2p = en.G2P(trf=False)
    result = g2p(args.text)

    ph = (result[0] if isinstance(result, tuple) else result).strip()

    FOLD = {
        "\u032a": "", "\u0329": "", "\u030d": "", "\u032f": "",
        "\u026d": "l", "\u026b": "l", "\u0275": "ø",
        "\u03b5": "ɛ", "\x05": "", "\x06": "", "\x07": "",
        "\x08": "", "{": "", "}": "", "[": "", "]": "",
        "¿": "", "¡": "", "\u202f": " "
    }

    for a, b in FOLD.items():
        ph = ph.replace(a, b)

else:
    raise NotImplementedError(
        "Hindi frontend has not yet been connected. "
        "Hindi model and voice assets are detected, but need "
        "the exact Hindi phonemization code from the Colab experiment."
    )

# ================= TOKENIZATION =================

ids = [0] + [
    vocab.get(c, vocab.get(",", 3) if c in "()" else None)
    for c in ph
]

unknown = [c for c, i in zip(ph, ids[1:]) if i is None]
ids = [i for i in ids if i is not None] + [10, 0]

if unknown:
    print("Unknown symbols:", sorted(set(unknown)))

if len(ids) <= 3:
    raise ValueError("No valid phoneme tokens")

print("\nPhonemes:", ph)
print("Tokens:", len(ids))

# ================= ONNX SESSION =================

opt = ort.SessionOptions()
opt.intra_op_num_threads = args.threads
opt.inter_op_num_threads = 1
opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

print("\nLoading:", MODEL_FILE)

start = time.perf_counter()

sess = ort.InferenceSession(
    str(MODEL_FILE),
    opt,
    providers=["CPUExecutionProvider"]
)

load_time = time.perf_counter() - start

# ================= SYNTHESIS =================

style = voice[min(len(ids)-1, len(voice)-1)][None].astype(np.float32)

start = time.perf_counter()

audio, durations = sess.run(
    ["waveform", "durations"],
    {
        "input_ids": np.array([ids], dtype=np.int64),
        "style": style,
        "speed": np.array([SPEED], dtype=np.float32)
    }
)

infer_time = time.perf_counter() - start

# ================= AUDIO PROCESSING =================

audio = np.asarray(audio, dtype=np.float32).reshape(-1)
durations = np.asarray(durations).reshape(-1)

spf = max(1, round(len(audio) / max(int(durations.sum()), 1)))

lead = max(0, int(durations[0])-1) * spf
tail = max(0, int(durations[-1])-1) * spf

if lead + tail + spf < len(audio):
    audio = audio[lead:len(audio)-tail if tail else len(audio)]

audio = np.clip(audio, -1, 1)

fade = min(120, len(audio)//8)

if fade:
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)

# ================= SAVE =================

sf.write(str(OUT_FILE), audio, RATE, subtype="PCM_16")

duration = len(audio) / RATE
rtf = infer_time / duration if duration else 0

# ================= RESULTS =================

print("\n========== KITTEN TTS 2 NANO ==========")
print("Language:   ", LANG)
print("Model:      ", MODEL.upper())
print("Voice:      ", VOICE)
print("Threads:    ", args.threads)
print("Load time:  ", f"{load_time:.3f}s")
print("Inference:  ", f"{infer_time:.3f}s")
print("Audio:      ", f"{duration:.2f}s")
print("RTF:        ", f"{rtf:.3f}x")
print("Output:     ", OUT_FILE)
print("=======================================")