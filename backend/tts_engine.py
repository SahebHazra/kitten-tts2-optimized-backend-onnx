"""ONNX session, voice loading, audio processing, and synthesis."""

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from backend.kitten_config import ROOT, load_configuration
from backend.text_processor import text_to_tokens


def create_session(model_path: Path, threads: int):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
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


def load_voice(voice_path: Path, voice_name: str):
    with np.load(voice_path, allow_pickle=False) as voices:
        available = list(voices.files)

        if voice_name not in available:
            raise ValueError(
                f"Unknown voice: {voice_name}\n"
                f"Available voices: {available}"
            )

        voice = np.asarray(voices[voice_name], dtype=np.float32)

    if voice.ndim < 2:
        raise ValueError(f"Unexpected voice embedding shape: {voice.shape}")

    print(f"\nVoice: {voice_name}")
    print(f"Voice shape: {voice.shape}")
    return voice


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


def synthesize(args):
    total_start = time.perf_counter()

    settings = load_configuration(args.lang, args.model)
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

    voice = load_voice(settings["voice_path"], args.voice)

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

    input_ids = np.asarray([tokens], dtype=np.int64)

    # Kitten TTS 2 Nano selects the style row based on token length.
    style_index = min(len(tokens) - 1, voice.shape[0] - 1)
    style = voice[style_index:style_index + 1]
    speed = np.asarray([args.speed], dtype=np.float32)

    session = create_session(settings["model_path"], args.threads)

    input_names = {item.name for item in session.get_inputs()}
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

    output_names = [item.name for item in session.get_outputs()]
    output_values = session.run(None, feed)
    inference_time = time.perf_counter() - inference_start
    outputs = dict(zip(output_names, output_values))

    waveform_name = next(
        (name for name in output_names if "waveform" in name.lower()),
        None,
    )

    if waveform_name is None:
        raise RuntimeError(
            "Could not identify waveform output. "
            f"Available outputs: {output_names}"
        )

    audio = normalize_audio(outputs[waveform_name])
    duration = len(audio) / settings["sample_rate"]

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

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
