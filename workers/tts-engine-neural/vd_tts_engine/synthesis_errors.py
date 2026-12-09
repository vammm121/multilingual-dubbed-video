"""Typed synthesis failures shared by the adapter and HTTP boundary."""


class M5Truncated(RuntimeError):
    """M5 ran out of context or generation frames before a complete utterance."""
