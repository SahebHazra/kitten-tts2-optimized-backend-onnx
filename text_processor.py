"""English/Hindi phonemization and conversion to model token IDs."""

import re
import unicodedata

from phonemizer import phonemize as _phonemize

from kitten_config import FOLD


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


class UnknownTokenTracker:
    """Record words Misaki cannot resolve on its first pass."""

    def __init__(self):
        self.tokens = []

    def __call__(self, token):
        word = getattr(token, "text", str(token))
        self.tokens.append(word)
        return "", 1


class EspeakWordFallback:
    """Use eSpeak only for the individual token Misaki cannot resolve.

    Devanagari tokens are sent to the Hindi eSpeak voice; other unresolved
    tokens are sent to the English eSpeak voice.
    """

    def __call__(self, token):
        word = getattr(token, "text", str(token)).strip()
        if not word:
            return "", 1

        if DEVANAGARI_RE.search(word):
            language_code = "hi"
            language_name = "Hindi"
        else:
            language_code = "en-us"
            language_name = "English"

        phonemes = _espeak_result(word, language_code).strip()
        if not phonemes:
            raise RuntimeError(
                f"eSpeak {language_name} returned no phonemes for {word!r}."
            )

        print(
            f"[G2P] eSpeak {language_name} word fallback: "
            f"{word!r} -> {phonemes}"
        )
        return phonemes, 1


def _misaki_result(text: str, fallback) -> str:
    from misaki import en

    g2p = en.G2P(trf=False, fallback=fallback, unk="")
    result = g2p(text)
    phonemes = result[0] if isinstance(result, tuple) else result
    return str(phonemes).strip()


def _espeak_result(text: str, language_code: str) -> str:
    return _phonemize(
        text,
        language=language_code,
        backend="espeak",
        strip=True,
        preserve_punctuation=True,
        with_stress=False,
    )


def _normalize_phonemes(result: str) -> str:
    if not result:
        raise RuntimeError("The phonemizer returned empty output.")

    result = unicodedata.normalize("NFC", result)
    for source, replacement in FOLD.items():
        result = result.replace(source, replacement)
    return result


def phonemize(text: str, language: str, english_frontend: str = "misaki") -> str:
    text = text.strip()
    if not text:
        raise ValueError("Input text is empty.")

    text = re.sub(r"[^\S\n]+", " ", text)

    if language == "en" and english_frontend == "misaki":
        # First pass: Misaki handles the complete sentence and reports any
        # tokens it cannot resolve. No eSpeak call is made on this pass.
        tracker = UnknownTokenTracker()
        try:
            result = _misaki_result(text, tracker)
            if not tracker.tokens:
                print("[G2P] Misaki succeeded on the first pass.")
                return _normalize_phonemes(result)

            unique_tokens = list(dict.fromkeys(tracker.tokens))
            print(
                "[G2P] Misaki left unresolved token(s): "
                + ", ".join(repr(item) for item in unique_tokens)
            )
        except Exception as exc:
            raise RuntimeError(
                "Misaki English phonemization failed before word-level "
                f"fallback could run: {type(exc).__name__}: {exc}. "
                "If the input contains Hindi, check that the Hindi words "
                "are being passed through Misaki's fallback callback."
            ) from exc

        # Second pass: Misaki processes the full sentence again. Its fallback
        # callback sends only unresolved tokens to the appropriate eSpeak
        # voice (Hindi for Devanagari, English otherwise).
        try:
            result = _misaki_result(text, EspeakWordFallback())
            if not result:
                raise RuntimeError("Misaki returned empty output.")
            print(
                "[G2P] Word-level eSpeak fallback completed; "
                "Misaki retained for all resolved words."
            )
            return _normalize_phonemes(result)
        except Exception as exc:
            raise RuntimeError(
                "Word-level eSpeak fallback failed: "
                f"{type(exc).__name__}: {exc}. "
                "Make sure eSpeak NG and the Python phonemizer package are installed. "
                "Ubuntu: sudo apt install espeak-ng; "
                "Python: python -m pip install phonemizer"
            ) from exc

    # Hindi and explicitly selected English eSpeak mode.
    language_code = "en-us" if language == "en" else "hi"
    try:
        result = _espeak_result(text, language_code)
    except Exception as exc:
        raise RuntimeError(
            "eSpeak phonemization failed. Make sure eSpeak NG and the Python "
            "phonemizer package are installed. Ubuntu: sudo apt install espeak-ng; "
            "Python: python -m pip install phonemizer"
        ) from exc

    return _normalize_phonemes(result)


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
