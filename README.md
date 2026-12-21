Kitten TTS 2 Nano - optimized ONNX CPU backend
================================================

PROJECT STRUCTURE
-----------------
main.py                 CLI arguments and application entry point.
backend/
    kitten_config.py    Project paths, defaults, FOLD map, JSON/config loading.
    text_processor.py   Misaki/eSpeak phonemization and vocabulary tokenization.
    tts_engine.py       ONNX session, voice loading, audio normalization/synthesis.

Project assets remain at the repository root:
    config.json
    vocab.json
    models/
    g2p/
    output/              Created automatically when needed.

The backend modules are imported as the `backend` package. Python 3.3+
supports this layout as an implicit namespace package, so an
`backend/__init__.py` file is optional.

INSTALLATION
------------
Use the Python environment where the Kitten TTS 2 dependencies are installed:
    numpy
    onnxruntime
    soundfile
    phonemizer
    misaki==0.7.4

Hindi uses eSpeak directly. English defaults to Misaki with a staged
word-level fallback.

ENGLISH FALLBACK FLOW
---------------------
1. Misaki phonemizes the sentence.
2. If Misaki cannot resolve an individual word, the local pronunciation
   patch is tried for that word.
3. If the patch is empty or fails vocabulary validation, eSpeak is tried
   for that word only.
4. eSpeak language wrappers such as (hi) and (enus) are removed. Long-vowel
   marks are omitted and nasalized vowels are approximated as vowel + n.
   The result is checked against vocab.json before being accepted.
5. If neither fallback produces phonemes supported by vocab.json, that
   word is skipped and a warning is printed. Misaki continues with the
   remaining sentence; there is no whole-sentence eSpeak retry.

EXPERIMENTAL eSPEAK NORMALIZATION
---------------------------------
The test branch experiments with converting eSpeak IPA output into a
Kitten-compatible approximation. For example, (hi)hɛ̃(enus) becomes hɛn,
and kɛːseː becomes kɛse, subject to vocabulary validation. This is not a
true conversion into Misaki's phoneme system: nasalization and vowel length
are approximated and may change pronunciation. Compare generated audio
against the unmodified eSpeak output before deciding whether to keep it.

RUN
---
Run from the repository root.

Interactive:
    python main.py

English:
    python main.py --lang en --model int4 --voice max \
        --text "Hello! This is a test."

Hindi:
    python main.py --lang hi --model int4 --voice priya \
        --text "नमस्ते।"

Choose eSpeak for the complete English sentence explicitly:
    python main.py --lang en --english-frontend espeak \
        --text "Hello there."

Choose output path, speed, or thread count:
    python main.py --text "Hello." --output output/hello.wav \
        --speed 1.0 --threads 2

NOTES
-----
The backend resolves project assets relative to the repository root, not
the backend/ directory. Keep config.json, vocab.json, and models/ in their
existing root-level locations. Run the application with `python main.py`
from the repository root.
