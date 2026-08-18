"""The transcript: what was asked, what was answered, and what it cost.

deskagent answers out loud, and a spoken answer is gone the moment it finishes.
This window is where a name, a menu path or a number can be read again -- and,
when something fails, the only place the detail behind the one-sentence apology
can be seen.

It is a plain read-only view. It never sends anything: the orb starts turns and
the session runs them, so nothing here can be clicked into changing what
deskagent does. It also stays closed by default -- a window that steals focus is
a window that takes the user out of the application they were asking about.

Styling follows :mod:`deskagent.overlay.theme` rather than the OS, for one
reason: the transcript sits next to the orb and the annotations, and a stock grey
dialog beside amber ink on graphite looks like a different program.
"""

from __future__ import annotations

import logging
from collections import deque

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from deskagent.core.agent import Answer
from deskagent.core.events import Answered, Asked, Event, Failed
from deskagent.overlay.theme import Theme

__all__ = ["TranscriptWindow"]

log = logging.getLogger(__name__)

# The window opens at a readable size, not a square: answers are a few lines of
# prose and a narrow column makes them hard to scan.
DEFAULT_SIZE = (520, 420)


class TranscriptWindow(QWidget):
    """A capped scrollback of the conversation, styled like the rest of deskagent."""

    def __init__(
        self,
        *,
        theme: Theme,
        max_lines: int = 200,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.theme = theme
        # A deque, not the widget's own line limit: the widget trims from the top
        # by character count, which can cut an answer in half mid-sentence.
        self.lines: deque[str] = deque(maxlen=max(1, max_lines))

        self.setWindowTitle("deskagent transcript")
        self.resize(*DEFAULT_SIZE)

        self.view = QPlainTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setFrameStyle(0)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.view.setFont(self._font())
        self.view.setTextInteractionFlags(
            # Selectable so an answer can be copied; not editable, so the record
            # of what was actually said cannot be quietly rewritten.
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self._apply_theme()

    # -- writing ------------------------------------------------------------
    def add_question(self, question: str, *, from_voice: bool = False) -> None:
        # "voice" is worth marking: when a spoken question was transcribed wrong,
        # this line is where the user finds out that is what happened.
        who = "you (voice)" if from_voice else "you"
        self._add(f"{who} › {question}")

    def add_answer(self, answer: Answer) -> None:
        self._add(answer.text)
        note = _cost(answer)
        if note:
            self._add(f"   {note}")

    def add_note(self, note: str) -> None:
        """A line that is neither question nor answer -- a failure, a warning."""
        self._add(f"   {note}")

    def clear(self) -> None:
        self.lines.clear()
        self.view.clear()

    def listen(self, event: Event) -> None:
        """Subscriber for :class:`deskagent.core.events.EventBus`.

        Ignores state changes: the orb already shows those, and a transcript that
        logged "thinking" between every question would bury the answers.
        """
        if isinstance(event, Asked):
            self.add_question(event.question, from_voice=event.from_voice)
        elif isinstance(event, Answered):
            self.add_answer(event.answer)
        elif isinstance(event, Failed):
            self.add_note(event.text)

    # -- the pieces ---------------------------------------------------------
    def _add(self, line: str) -> None:
        self.lines.append(line)
        # Rewriting the whole document is what keeps the deque and the widget
        # agreeing about what has been trimmed. A few hundred lines of text is
        # nothing to Qt, and this only runs once per turn.
        self.view.setPlainText("\n".join(self.lines))
        self.view.moveCursor(QTextCursor.MoveOperation.End)

    def _font(self) -> QFont:
        font = QFont()
        font.setFamilies(list(self.theme.label_families))
        font.setPointSizeF(self.theme.label_size_pt + 1.0)
        return font

    def _apply_theme(self) -> None:
        palette = self.theme.palette
        self.setStyleSheet(
            f"QWidget {{ background: {palette.panel}; }}"
            f"QPlainTextEdit {{"
            f" background: {palette.panel};"
            f" color: {palette.text};"
            f" border: 1px solid {palette.panel_border};"
            f" padding: 10px;"
            f" selection-background-color: {palette.signal};"
            f" selection-color: {palette.panel};"
            f"}}"
        )


def _cost(answer: Answer) -> str:
    """One dim line saying what the answer took, or "" when it took nothing.

    Shown because the screenshot budget is the thing a user is most likely to
    want to check: "did it really need to look twice?" is a fair question, and
    the answer should not require reading a log file.
    """
    parts = []
    if answer.captures_used:
        parts.append(f"{answer.captures_used} screenshot(s)")
    if answer.shapes_drawn:
        parts.append(f"{answer.shapes_drawn} mark(s)")
    if answer.usage.total:
        parts.append(f"{answer.usage.total} tokens")
    if answer.ran_out_of_tools:
        parts.append("tool budget spent")
    return " · ".join(parts)
