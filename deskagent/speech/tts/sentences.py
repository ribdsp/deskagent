"""Cutting an answer into things worth speaking, without saying the punctuation.

Two jobs, both pure text, both here because they are the parts most likely to be
wrong in a way nobody notices until they hear it.

*Splitting.* The reason to split at all is latency: synthesising a whole answer
before the first word is heard means several seconds of silence after someone asks
a question, while synthesising the first sentence alone takes a fraction of that
and the rest is prepared while it plays. The reason to split *carefully* is that a
naive ``text.split(".")`` says "config" and "yaml" as two separate sentences, with
a request and a gap between them -- and does the same to ``1.5``, ``e.g.`` and
every version number. So a full stop only ends a sentence when whitespace follows
it and the word before it is not an abbreviation or an initial.

*Cleaning.* A language model writes for a screen: asterisks for emphasis,
backticks around key names, ``[text](url)`` links, ``-`` bullets. A voice reads
those out as noise, and a URL read aloud is the worst of them. Markup is removed
and the words inside it are kept -- including the contents of code blocks, because
a voice that silently skipped half an answer would be worse than one that reads a
key name.

There is a maximum length as well as a minimum. The maximum keeps one enormous
sentence from becoming several seconds of dead air before playback starts; the
minimum stops ``"Yes."`` from costing its own round trip to the provider. Both are
in characters, which is a crude proxy for duration and the only one available
before the audio exists.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

__all__ = [
    "MAX_SENTENCE_CHARS",
    "MIN_SENTENCE_CHARS",
    "into_sentences",
    "speakable",
]

# About fifteen seconds of speech. Long enough that ordinary sentences are never
# cut, short enough that a run-on paragraph still starts playing quickly.
MAX_SENTENCE_CHARS: Final = 200
# Below this, a piece is joined to its neighbour rather than sent on its own: the
# round trip would cost more than the words are worth.
MIN_SENTENCE_CHARS: Final = 24

# End a sentence when whitespace follows. "..." and "?!" are runs of these.
TERMINATORS: Final = ".!?…"
# CJK punctuation is written without a following space, so it ends a sentence on
# its own. Without this, a Japanese or Chinese answer is one single piece.
HARD_STOPS: Final = "。！？；"

# Words that take a full stop without ending anything. Kept deliberately short:
# every entry is also a word that could genuinely end a sentence, and a wrong
# guess here joins two sentences (mildly worse pacing) rather than splitting one
# (an audible stutter), which is why the list errs towards omission. Indonesian
# is included because that is what this is used in.
ABBREVIATIONS: Final = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "fig",
        "approx",
        "al",
        "inc",
        "ltd",
        "cf",
        "dll",
        "dsb",
        "dst",
        "tsb",
        "yg",
        "hlm",
        "spt",
    }
)

# Where a long piece is allowed to break, best first. The separator stays with the
# first half so the pause lands where the writing already had one.
BREAK_AT: Final = (", ", "; ", ": ", " ")

# -- markup, in the order it has to be removed -------------------------------
# Fence lines only: the code between them is kept, because a voice that skipped
# it would leave out the part of the answer the user most needs.
_FENCE = re.compile(r"^\s*```.*$", re.MULTILINE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET = re.compile(r"^\s{0,4}[-*+•]\s+", re.MULTILINE)
# Links before emphasis: the URL is dropped and the label kept.
_LINK = re.compile(r"\[([^\]\n]+)\]\([^)\n]*\)")
_BOLD = re.compile(r"\*\*([^*\n]+)\*\*")
_BOLD_UNDER = re.compile(r"__([^_\n]+)__")
# Single-character emphasis only outside words, so snake_case survives intact.
_EMPHASIS = re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])|(?<![\w_])_([^_\n]+)_(?![\w_])")
_CODE = re.compile(r"`+([^`\n]*)`+")
# A trailing full stop after the closing bracket of an abbreviation-like token.
_LAST_WORD = re.compile(r"([A-Za-z]+)\.$")


def speakable(text: str) -> str:
    """The same answer with its markup removed and its lines kept.

    Newlines survive on purpose: a list item and a heading are sentence
    boundaries that a model writes without any full stop at all.
    """
    stripped = _FENCE.sub("", text)
    stripped = _LINK.sub(r"\1", stripped)
    stripped = _BOLD.sub(r"\1", stripped)
    stripped = _BOLD_UNDER.sub(r"\1", stripped)
    stripped = _EMPHASIS.sub(lambda match: match.group(1) or match.group(2), stripped)
    stripped = _CODE.sub(r"\1", stripped)
    stripped = _HEADING.sub("", stripped)
    stripped = _BULLET.sub("", stripped)

    lines = [" ".join(line.split()) for line in stripped.splitlines()]
    # A line with no letter or digit is decoration -- a horizontal rule, a table
    # border, a row of dashes -- and reading it out loud is pure noise.
    return "\n".join(line for line in lines if _has_speech(line))


def into_sentences(text: str, *, max_chars: int = MAX_SENTENCE_CHARS) -> tuple[str, ...]:
    """The answer as pieces to synthesise, in the order they are spoken."""
    limit = max(1, max_chars)
    cleaned = speakable(text)
    if not cleaned:
        return ()

    pieces: list[str] = []
    for line in cleaned.split("\n"):
        for found in _split_line(line):
            piece = found.strip()
            if _has_speech(piece):
                pieces.extend(_fit(piece, limit))
    return _merged(pieces, limit)


def _has_speech(text: str) -> bool:
    """Whether there is anything in here a voice could pronounce."""
    return any(char.isalnum() for char in text)


def _split_line(line: str) -> Iterator[str]:
    """One line, cut at every full stop that really ends a sentence."""
    start = index = 0
    while index < len(line):
        if line[index] in HARD_STOPS:
            index += 1
            yield line[start:index]
            start = index
            continue
        if line[index] not in TERMINATORS:
            index += 1
            continue

        end = index + 1
        while end < len(line) and line[end] in TERMINATORS:
            end += 1  # "..." and "?!" end one sentence, not three
        # No whitespace after it means it is inside something: a file name, a
        # decimal, a URL, a version number.
        if end < len(line) and not line[end].isspace():
            index = end
            continue
        if _is_abbreviation(line[:end]):
            index = end
            continue

        yield line[start:end]
        start = index = end

    if line[start:].strip():
        yield line[start:]


def _is_abbreviation(upto: str) -> bool:
    """Whether the full stop at the end of ``upto`` belongs to a word.

    A single letter covers both an initial (``J. Smith``) and the tail of a
    dotted abbreviation (``e.g.``), which is why the list does not need entries
    for either.
    """
    found = _LAST_WORD.search(upto)
    if found is None:
        return False
    word = found.group(1).lower()
    return len(word) == 1 or word in ABBREVIATIONS


def _fit(piece: str, limit: int) -> Iterator[str]:
    """Break a piece too long to start playing promptly, at its own pauses."""
    while len(piece) > limit:
        cut = _break_point(piece, limit)
        head = piece[:cut].strip()
        if head:
            yield head
        piece = piece[cut:].strip()
    if piece:
        yield piece


def _break_point(piece: str, limit: int) -> int:
    """Where to cut: the last natural pause inside the limit, else the limit."""
    window = piece[: limit + 1]
    for separator in BREAK_AT:
        at = window.rfind(separator)
        # A break in the first third would emit a fragment. Cutting mid-word at
        # the limit is less noticeable than "In order" as its own sentence.
        if at > limit // 3:
            return at + len(separator) - 1
    return limit


def _merged(pieces: list[str], limit: int) -> tuple[str, ...]:
    """Join pieces too short to be worth their own request."""
    floor = min(MIN_SENTENCE_CHARS, max(1, limit // 3))
    joined: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if joined and len(joined[-1]) < floor and len(joined[-1]) + len(piece) + 1 <= limit:
            joined[-1] = f"{joined[-1]} {piece}"
        else:
            joined.append(piece)
    # A short last piece has nothing after it to merge into, so it merges back.
    # It plays last, where the extra length costs no first-word latency at all.
    if (
        len(joined) > 1
        and len(joined[-1]) < floor
        and len(joined[-2]) + len(joined[-1]) + 1 <= limit
    ):
        tail = joined.pop()
        joined[-1] = f"{joined[-1]} {tail}"
    return tuple(joined)
