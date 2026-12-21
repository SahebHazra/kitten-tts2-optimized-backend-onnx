"""English/Hindi phonemization and conversion to model token IDs."""

import re
import unicodedata

from phonemizer import phonemize as _phonemize

from backend.kitten_config import FOLD


class PatchThenEspeakFallback:
    """Patch an unresolved Misaki word, then try word-level eSpeak.

    Misaki invokes this callback only for unresolved words. A valid patch is
    preferred; eSpeak is tried only when the patch is empty or incompatible
    with the model vocabulary. If both fail validation, the word is skipped.
    """

    LETTER_PHONEMES = {
        "a": "ˈA", "b": "bˈi", "c": "sˈi", "d": "dˈi", "e": "ˈi",
        "f": "ˈɛf", "g": "ʤˈi", "h": "ˈAʧ", "i": "ˈI", "j": "ʤˈA",
        "k": "kˈA", "l": "ˈɛl", "m": "ˈɛm", "n": "ˈɛn", "o": "ˈO",
        "p": "pˈi", "q": "kˈju", "r": "ˈɑɹ", "s": "ˈɛs", "t": "tˈi",
        "u": "jˈu", "v": "vˈi", "w": "dˈʌbəl jˈu", "x": "ˈɛks",
        "y": "wˈI", "z": "zˈi",
    }

    def __init__(self, vocab):
        self.vocab_chars = set(vocab)
        self.skipped = []

    def _normalize(self, phonemes):
        phonemes = unicodedata.normalize("NFC", str(phonemes or "").strip())
        for source, replacement in FOLD.items():
            phonemes = phonemes.replace(source, replacement)
        return phonemes

    def _normalize_espeak(self, phonemes):
        """Convert eSpeak's wrapped IPA into a Kitten-friendly approximation.

        eSpeak may surround a word with language tags such as (hi) and
        (enus). Those are metadata, not phonemes. The English Kitten model
        also has no language-switch mechanism, so remove the wrappers and
        conservatively normalize length/nasalization before vocab validation.
        """
        phonemes = unicodedata.normalize("NFD", str(phonemes or "").strip())
        phonemes = re.sub(r"\([a-z]{2,8}\)", "", phonemes)

        # Approximate IPA features with ordinary phoneme sequences used by
        # the English model: nasalized vowels become vowel + /n/, and vowel
        # length is omitted. Vocabulary validation below rejects unknowns.
        phonemes = re.sub(r"([aeiouɑæɛɪɔʊəɐ])\u0303", r"\1n", phonemes)
        phonemes = phonemes.replace("ː", "")
        phonemes = phonemes.replace("ɐ", "ə")
        phonemes = unicodedata.normalize("NFC", phonemes)

        for source, replacement in FOLD.items():
            phonemes = phonemes.replace(source, replacement)
        return phonemes

    def _valid(self, phonemes):
        return bool(phonemes) and all(
            char.isspace() or char in self.vocab_chars for char in phonemes
        )

    def _patch(self, word):
        if not word or not word.isalpha() or not word.isascii():
            return ""
        try:
            return " ".join(self.LETTER_PHONEMES[char.lower()] for char in word)
        except KeyError:
            return ""

    def __call__(self, token):
        word = getattr(token, "text", str(token)).strip()
        if not word:
            return "", 1

        # Stage 1: try the local pronunciation patch.
        patched = self._normalize(self._patch(word))
        if self._valid(patched):
            print(f"[G2P] Patch accepted: {word!r} -> {patched}")
            return patched, 1

        # Stage 2: try eSpeak for this word only.
        try:
            spoken = _phonemize(
                word,
                language="en-us",
                backend="espeak",
                strip=True,
                preserve_punctuation=False,
                with_stress=False,
            )
        except Exception as exc:
            spoken = ""
            reason = f"{type(exc).__name__}: {exc}"
        else:
            reason = "eSpeak returned no usable pronunciation"

        raw_spoken = spoken
        spoken = self._normalize_espeak(spoken)
        if self._valid(spoken):
            print(
                f"[G2P] eSpeak fallback accepted: {word!r} -> {spoken} "
                f"(normalized from {raw_spoken!r})"
            )
            return spoken, 1

        self.skipped.append(word)
        print(
            f"[G2P] Skipping unresolved word {word!r}: "
            f"patch and eSpeak both failed validation ({reason})."
        )
        return "", 1


def phonemize(
    text: str,
    language: str,
    english_frontend: str = "misaki",
    vocab=None,
) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Input text is empty.")

    text = re.sub(r"[^\S\n]+", " ", text)

    if language == "en" and english_frontend == "misaki":
        try:
            from misaki import en

            fallback = PatchThenEspeakFallback(vocab or {})
            g2p = en.G2P(trf=False, fallback=fallback, unk="")
            g2p_result = g2p(text)
            result = (
                g2p_result[0]
                if isinstance(g2p_result, tuple)
                else g2p_result
            )
            result = str(result).strip()

            if fallback.skipped:
                print(
                    "[G2P] Skipped unresolved word(s): "
                    + ", ".join(repr(word) for word in fallback.skipped)
                )
            elif not any(
                line.startswith("[G2P] Patch accepted:")
                or line.startswith("[G2P] eSpeak fallback accepted:")
                for line in []
            ):
                print("[G2P] Misaki phonemization completed.")

        except Exception as exc:
            raise RuntimeError(
                "Misaki English phonemization failed. "
                f"Original error: {type(exc).__name__}: {exc}"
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
                "eSpeak phonemization failed. Make sure eSpeak NG and the "
                "Python phonemizer package are installed. Ubuntu: "
                "sudo apt install espeak-ng; Python: "
                "python -m pip install phonemizer"
            ) from exc

    if not result:
        raise RuntimeError("The phonemizer returned empty output.")

    return _normalize_phonemes(result)


def _normalize_phonemes(result: str) -> str:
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
    phonemes = phonemize(text, language, english_frontend, vocab)

    print("\nPhonemes:")
    print(phonemes)

    tokens = [bos_id]
    unknown = []

    for char in phonemes:
        if char in "()":
            char = ","

        if char in vocab:
            token_id = int(vocab[char])
            if not 0 <= token_id < vocab_size:
                raise ValueError(f"Invalid vocabulary ID {token_id} for {char!r}")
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
