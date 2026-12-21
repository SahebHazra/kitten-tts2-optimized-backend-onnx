"""English/Hindi phonemization and conversion to model token IDs."""

import re
import unicodedata

from phonemizer import phonemize as _phonemize

from kitten_config import FOLD


class LetterNameFallback:
    """Spell unresolved alphabetic English tokens using letter names."""

    LETTER_PHONEMES = {
        "a": "ˈA", "b": "bˈi", "c": "sˈi", "d": "dˈi",
        "e": "ˈi", "f": "ˈɛf", "g": "ʤˈi", "h": "ˈAʧ",
        "i": "ˈI", "j": "ʤˈA", "k": "kˈA", "l": "ˈɛl",
        "m": "ˈɛm", "n": "ˈɛn", "o": "ˈO", "p": "pˈi",
        "q": "kˈju", "r": "ˈɑɹ", "s": "ˈɛs", "t": "tˈi",
        "u": "jˈu", "v": "vˈi", "w": "dˈʌbəl jˈu",
        "x": "ˈɛks", "y": "wˈI", "z": "zˈi",
    }

    def __call__(self, token):
        word = getattr(token, "text", str(token))
        if word and word.isalpha():
            return " ".join(self.LETTER_PHONEMES[c.lower()] for c in word), 1
        return "", 1


class UnknownTokenTracker:
    """Record words Misaki cannot resolve on its first pass."""

    def __init__(self):
        self.tokens = []

    def __call__(self, token):
        word = getattr(token, "text", str(token))
        self.tokens.append(word)
        return "", 1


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
        tracker = UnknownTokenTracker()
        first_error = None

        # Pass 1: let Misaki handle the text normally while tracking words
        # that would otherwise be silently dropped as unknown.
        try:
            result = _misaki_result(text, tracker)
            if not tracker.tokens:
                print("[G2P] Misaki succeeded on the first pass.")
                return _normalize_phonemes(result)
            print(
                "[G2P] Misaki left unresolved token(s): "
                + ", ".join(repr(item) for item in tracker.tokens)
            )
        except Exception as exc:
            first_error = exc
            print(
                "[G2P] Misaki first pass failed: "
                f"{type(exc).__name__}: {exc}"
            )

        # Pass 2: conditionally patch unresolved alphabetic words with
        # letter-name pronunciations, then retry Misaki.
        try:
            result = _misaki_result(text, LetterNameFallback())
            if result:
                print("[G2P] Conditional patch succeeded; using Misaki output.")
                return _normalize_phonemes(result)
            raise RuntimeError("Misaki returned empty output after patching.")
        except Exception as patch_error:
            print(
                "[G2P] Conditional patch/retry failed: "
                f"{type(patch_error).__name__}: {patch_error}"
            )

        # Pass 3: final fallback. This also handles non-Latin input that
        # Misaki's English frontend cannot process (for example Devanagari).
        try:
            result = _espeak_result(text, "en-us")
            print("[G2P] Using eSpeak English fallback.")
            return _normalize_phonemes(result)
        except Exception as exc:
            detail = (
                f"Misaki first pass: {type(first_error).__name__}: {first_error}; "
                if first_error is not None else ""
            )
            raise RuntimeError(
                "Misaki and its conditional patch both failed, and eSpeak "
                "English fallback also failed. " + detail +
                f"eSpeak error: {type(exc).__name__}: {exc}.\n"
                "Make sure eSpeak NG and the Python phonemizer package are installed.\n"
                "Ubuntu: sudo apt install espeak-ng\n"
                "Python: python -m pip install phonemizer"
            ) from exc

    # Hindi remains on eSpeak. Explicit English eSpeak mode also comes here.
    language_code = "en-us" if language == "en" else "hi"
    try:
        result = _espeak_result(text, language_code)
    except Exception as exc:
        raise RuntimeError(
            "eSpeak phonemization failed. Make sure eSpeak NG and the Python "
            "phonemizer package are installed.\n"
            "Ubuntu: sudo apt install espeak-ng\n"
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
