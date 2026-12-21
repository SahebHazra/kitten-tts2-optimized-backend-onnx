Kitten TTS 2 Nano - split Python project
========================================

FILES
-----
main.py             CLI arguments and application entry point.
kitten_config.py    Project paths, defaults, FOLD map, JSON/config loading.
text_processor.py   Misaki/eSpeak phonemization and vocabulary tokenization.
tts_engine.py       ONNX session, voice loading, audio normalization/synthesis.

KEEP THESE ORIGINAL ASSETS
--------------------------
Place the four Python files beside your existing:
    config.json
    vocab.json
    models/
    output/   (created automatically if needed)

The existing models/ directory structure is not changed.

INSTALLATION
------------
Use the Python environment where your current Kitten TTS 2 dependencies
are installed. The script needs:
    numpy
    onnxruntime
    soundfile
    phonemizer
    misaki==0.7.4  (for the Misaki English frontend)

Hindi continues to use eSpeak, as in the uploaded script.

RUN
---
Interactive:
    python main.py

English:
    python main.py --lang en --model int4 --voice max \
        --text "Hello! This is a test."

Hindi:
    python main.py --lang hi --model int4 --voice priya \
        --text "नमस्ते।"

English fallback order (default):
    1. Misaki G2P first pass.
    2. If Misaki reports unresolved words or raises an error, retry Misaki
       with conditional letter-name spelling for unresolved alphabetic words.
    3. If the patched Misaki retry still fails, use eSpeak English.

Choose eSpeak for English directly:
    python main.py --lang en --english-frontend espeak \
        --text "Hello there."

Choose output path, speed, or thread count:
    python main.py --text "Hello." --output output/hello.wav \
        --speed 1.0 --threads 2

NOTES
-----
This is a modular split of the uploaded test3.py pipeline. It retains the
same model/config/vocabulary paths, INT4/INT8 choices, Misaki/eSpeak
selection, Hindi eSpeak path, FOLD normalization, token handling,
ONNX CPU settings, voice selection, and audio output behavior.

English G2P uses a three-stage fallback: normal Misaki, a conditional
Misaki retry with letter-name spelling for unresolved alphabetic tokens,
then eSpeak English if the retry fails. Hindi continues to use eSpeak.
