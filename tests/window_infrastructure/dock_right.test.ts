import { describe, expect, it } from "vitest";
import {
  DEFAULT_PANEL_WIDTH,
  MIN_PANEL_WIDTH,
  type Rectangle,
  applyDockedBounds,
  clampPanelWidth,
  dockedBounds,
} from "@/window_infrastructure/dock_right";

// The two work areas this machine actually reports, measured via Electron's
// screen module: a 1920x1080 primary at 125% scaling (1536x864 DIP, 816 tall once
// the taskbar takes its cut) and a secondary display sitting to the *left* of it,
// which is where the negative origin comes from.
const PRIMARY = { x: 0, y: 0, width: 1536, height: 816 } as const;
const SECONDARY_LEFT = { x: -1366, y: 187, width: 1366, height: 720 } as const;

describe("dockedBounds", () => {
  it("pins the panel to the right edge of the primary work area", () => {
    expect(dockedBounds(PRIMARY, DEFAULT_PANEL_WIDTH)).toEqual({
      x: 1116,
      y: 0,
      width: 420,
      height: 816,
    });
  });

  it("stays on a display whose origin is negative", () => {
    // The bug this guards against is computing `width - panelWidth` and landing
    // the panel on the primary display instead of the one the cursor is on.
    expect(dockedBounds(SECONDARY_LEFT, DEFAULT_PANEL_WIDTH)).toEqual({
      x: -420,
      y: 187,
      width: 420,
      height: 720,
    });
  });

  it("fills the work area vertically, leaving the taskbar its space", () => {
    const bounds = dockedBounds(PRIMARY, DEFAULT_PANEL_WIDTH);
    expect(bounds.y).toBe(PRIMARY.y);
    expect(bounds.height).toBe(PRIMARY.height);
    // 816 rather than the display's 864: the taskbar is excluded.
    expect(bounds.height).toBeLessThan(864);
  });

  it("keeps a clamped width and its x in agreement", () => {
    const narrow = dockedBounds(PRIMARY, 50);
    expect(narrow.width).toBe(MIN_PANEL_WIDTH);
    expect(narrow.x + narrow.width).toBe(PRIMARY.x + PRIMARY.width);
  });
});

describe("clampPanelWidth", () => {
  it("refuses widths too narrow to read", () => {
    expect(clampPanelWidth(120, PRIMARY)).toBe(MIN_PANEL_WIDTH);
  });

  it("refuses to swallow more than 60% of the work area", () => {
    expect(clampPanelWidth(5000, PRIMARY)).toBe(921); // floor(1536 * 0.6)
  });

  it("lets a dragged width through untouched", () => {
    expect(clampPanelWidth(560, PRIMARY)).toBe(560);
  });

  it("rounds fractional widths, because window bounds are integers", () => {
    expect(clampPanelWidth(420.6, PRIMARY)).toBe(421);
  });

  it("falls back to the default width when the stored value is unusable", () => {
    expect(clampPanelWidth(Number.NaN, PRIMARY)).toBe(DEFAULT_PANEL_WIDTH);
  });

  it("prefers a readable panel over the 60% rule on a very narrow display", () => {
    // 60% of 400 is 240, which is unusable; the minimum wins even though it
    // overflows the fraction.
    expect(clampPanelWidth(DEFAULT_PANEL_WIDTH, { x: 0, y: 0, width: 400, height: 800 })).toBe(
      MIN_PANEL_WIDTH,
    );
  });
});

/** A window that accepts placement, like a cooperative compositor. */
function obedientPanel(): { getBounds(): Rectangle; setBounds(b: Rectangle): void } {
  let bounds: Rectangle = { x: 0, y: 0, width: 800, height: 600 };
  return { getBounds: () => bounds, setBounds: (next) => { bounds = next; } };
}

describe("applyDockedBounds", () => {
  it("places the window and reports the placement took", () => {
    const outcome = applyDockedBounds(obedientPanel(), PRIMARY, DEFAULT_PANEL_WIDTH);

    expect(outcome.honoured).toBe(true);
    expect(outcome.actual).toEqual({ x: 1116, y: 0, width: 420, height: 816 });
  });

  it("forgives the couple of pixels a frameless window adds to its own width", () => {
    // Measured on this machine: a 420-wide frameless window reports back 422.
    const dwmBorder = {
      getBounds: () => ({ x: 1116, y: 0, width: 422, height: 816 }),
      setBounds: () => undefined,
    };

    expect(applyDockedBounds(dwmBorder, PRIMARY, DEFAULT_PANEL_WIDTH).honoured).toBe(true);
  });

  it("reports a window Windows clipped to part of the work area", () => {
    // The real misplacement seen on a launch identical to two that worked: docked to
    // the right edge, correct width, but starting most of the way down the screen.
    const clipped = {
      getBounds: () => ({ x: 1116, y: 595, width: 422, height: 221 }),
      setBounds: () => undefined,
    };

    const outcome = applyDockedBounds(clipped, PRIMARY, DEFAULT_PANEL_WIDTH);

    expect(outcome.honoured).toBe(false);
    // Both numbers travel to the caller, so the log line can say asked-versus-got.
    expect(outcome.wanted.height).toBe(816);
    expect(outcome.actual.height).toBe(221);
  });

  it("reports a window that landed on the wrong display", () => {
    const wrongDisplay = {
      getBounds: () => ({ x: -420, y: 187, width: 420, height: 720 }),
      setBounds: () => undefined,
    };

    expect(applyDockedBounds(wrongDisplay, PRIMARY, DEFAULT_PANEL_WIDTH).honoured).toBe(false);
  });

  it("re-docking an already docked window changes nothing", () => {
    const panel = obedientPanel();

    const first = applyDockedBounds(panel, PRIMARY, DEFAULT_PANEL_WIDTH);
    const second = applyDockedBounds(panel, PRIMARY, DEFAULT_PANEL_WIDTH);

    // Idempotent, which is what makes it safe to call at first paint and on show.
    expect(second.actual).toEqual(first.actual);
    expect(second.honoured).toBe(true);
  });

  it("moves a docked panel to the display the caller names", () => {
    const panel = obedientPanel();

    applyDockedBounds(panel, PRIMARY, DEFAULT_PANEL_WIDTH);
    const moved = applyDockedBounds(panel, SECONDARY_LEFT, DEFAULT_PANEL_WIDTH);

    expect(moved.actual).toEqual({ x: -420, y: 187, width: 420, height: 720 });
  });
});
