"""Overlay colours and stroke weights.

Kept free of Qt so the values are testable and so a theme can be described in
configuration later without dragging a GUI import into the config layer.

The visual direction is deliberate rather than default: a graphite panel, one
warm amber signal colour for annotations and the "listening" state, cyan for
"speaking", thin 2px strokes with a soft glow, and monospace labels. Amber on
graphite stays legible on top of arbitrary application colours, which is the
actual constraint -- the overlay has no control over what is behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["THEMES", "Palette", "Theme", "theme_by_name"]


@dataclass(frozen=True, slots=True)
class Palette:
    """Colours as ``#rrggbb``; alpha is applied by the painter, not baked in."""

    signal: str = "#ffb020"  # annotations, and the listening state
    speak: str = "#42d6cd"  # the answering state
    warn: str = "#ff6a55"
    panel: str = "#17181b"  # callout cards, orb body
    panel_border: str = "#33363d"
    text: str = "#f4f2ee"
    text_muted: str = "#a7a9b0"
    shadow: str = "#000000"

    def for_tone(self, tone: str) -> str:
        return {"signal": self.signal, "info": self.speak, "warn": self.warn}.get(tone, self.signal)


@dataclass(frozen=True, slots=True)
class Theme:
    """Everything the painter needs, in logical points.

    Sizes are logical because the painter draws in a window whose device pixel
    ratio Qt already applies; using physical pixels here would make strokes twice
    as thick on a 200% display.
    """

    name: str = "graphite"
    palette: Palette = field(default_factory=Palette)

    stroke_pt: float = 2.0
    glow_pt: float = 6.0
    glow_alpha: int = 70

    # A circle needs to sit outside the control it rings, or it hides the thing
    # it is pointing at.
    circle_margin_pt: float = 6.0
    # How much of the screen a spotlight keeps visible around its target.
    spotlight_feather_pt: float = 24.0
    spotlight_dim_alpha: int = 140

    underline_offset_pt: float = 3.0
    arrow_head_pt: float = 14.0

    badge_diameter_pt: float = 26.0
    callout_padding_pt: float = 8.0
    callout_radius_pt: float = 6.0
    callout_max_width_pt: float = 320.0
    callout_gap_pt: float = 14.0
    callout_alpha: int = 235

    label_families: tuple[str, ...] = (
        "Cascadia Mono",
        "Consolas",
        "SF Mono",
        "DejaVu Sans Mono",
        "monospace",
    )
    label_size_pt: float = 10.0
    label_alpha: int = 235

    # Estimated positions are drawn dashed. The user can then see at a glance
    # whether deskagent knows where the control is or is only guessing.
    dash_pattern: tuple[float, ...] = (4.0, 3.0)

    def color_for(self, tone: str) -> str:
        return self.palette.for_tone(tone)


THEMES: dict[str, Theme] = {
    "graphite": Theme(),
    # Same geometry, higher-contrast ink for bright desktops and screen sharing.
    "high-contrast": Theme(
        name="high-contrast",
        palette=Palette(
            signal="#ff8a00",
            speak="#00b8ad",
            warn="#e00000",
            panel="#000000",
            panel_border="#ffffff",
            text="#ffffff",
            text_muted="#d0d0d0",
        ),
        stroke_pt=3.0,
        glow_alpha=0,
        callout_alpha=255,
    ),
}


def theme_by_name(name: str) -> Theme:
    """Look up a theme, falling back to ``graphite``.

    An unknown theme name is a configuration typo, not a reason to refuse to
    draw: losing the annotation would cost the user more than the wrong colour.
    """
    return THEMES.get(name.strip().lower(), THEMES["graphite"])
