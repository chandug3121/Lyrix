"""Errors that can reach the user.

Every subclass carries a short, friendly ``user_message``. The API shows
that message and never the internal details, which are only logged.
"""

from __future__ import annotations


class LyrixError(Exception):
    user_message = "Something went wrong. Please try again."

    def __init__(self, detail: str = "", user_message: str | None = None) -> None:
        super().__init__(detail or self.user_message)
        if user_message:
            self.user_message = user_message


class RateLimitError(LyrixError):
    user_message = "You've made a lot of these in the last hour. Please try again later."

    def __init__(self, detail: str = "", user_message: str | None = None, retry_after: int = 60) -> None:
        super().__init__(detail, user_message)
        self.retry_after = retry_after  # seconds


class FetchError(LyrixError):
    user_message = "Couldn't get that song."


class AudioError(LyrixError):
    user_message = "We couldn't read that audio."


class SeparationError(LyrixError):
    user_message = "Couldn't split the vocals. Try a shorter song."


class AnalysisError(LyrixError):
    user_message = "We couldn't hear any singing in this song."


class WordTimingError(LyrixError):
    user_message = "Couldn't time the words in this song."


class PhraseEditError(LyrixError):
    user_message = "Couldn't save your phrase changes. Please try again."


class AlignmentError(LyrixError):
    user_message = "Couldn't match your lyrics to the song."


class TtsError(LyrixError):
    user_message = "The Telugu voice engine is unavailable. Please retry."


class ConversionError(LyrixError):
    user_message = "Voice conversion failed. Please retry."


class MixError(LyrixError):
    user_message = "Couldn't mix your parody. Please retry."
