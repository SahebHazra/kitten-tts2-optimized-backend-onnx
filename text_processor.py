"""English/Hindi phonemization and conversion to model token IDs."""

import re
import unicodedata

from phonemizer import phonemize as _phonemize

from kitten_config import FOLD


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
                "Misaki English phonemization failed. "
                "Original error: "
                f"{type(exc).__name__}: {exc}"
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
        # Preserve the original punctuation handling.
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
        message = f"Unknown phoneme characters skipped: {unknown_text!r}"

        if strict:
            raise ValueError(message)

        print(f"\n[WARNING] {message}")

    if len(tokens) == 1:
        raise ValueError("No valid phoneme tokens were generated.")

    tokens.append(eos_id)
    return tokens
