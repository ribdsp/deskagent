/**
 * Where the panel sits.
 *
 * Deliberately pure: no Electron import, no side effects, so the arithmetic that
 * decides whether the panel lands on screen can be tested against the real
 * display layouts of this machine instead of being eyeballed once and trusted.
 *
 * The panel is pinned to the right edge of a *work area*, never a display's full
 * bounds -- the taskbar keeps the space it reserved. This is an overlay: windows
 * underneath keep their size. Reserving desktop space would need
 * `SHAppBarMessage`, which Electron does not expose.
 */

export interface Rectangle {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export const DEFAULT_PANEL_WIDTH = 420;

/** Below this the composer and approval cards stop being readable. */
export const MIN_PANEL_WIDTH = 320;

/** A panel that eats most of the screen has stopped being a panel. */
export const MAX_PANEL_FRACTION = 0.6;

/**
 * Keeps a remembered or dragged width inside what the current display can
 * actually accommodate. A stored width from a wide monitor must not strand the
 * panel off-screen when the app next starts on the laptop display.
 */
export function clampPanelWidth(requestedWidth: number, workArea: Rectangle): number {
  const ceiling = Math.max(MIN_PANEL_WIDTH, Math.floor(workArea.width * MAX_PANEL_FRACTION));
  if (!Number.isFinite(requestedWidth)) return Math.min(DEFAULT_PANEL_WIDTH, ceiling);
  return Math.min(Math.max(Math.round(requestedWidth), MIN_PANEL_WIDTH), ceiling);
}

/**
 * The panel's bounds on a given work area, in DIPs -- the unit Electron's
 * `screen` module and `BrowserWindow` both speak.
 *
 * `workArea.x` is regularly negative on this machine (the secondary display sits
 * to the left of the primary at x=-1366), so the right edge is
 * `x + width - panelWidth` and never `screenWidth - panelWidth`.
 */
export function dockedBounds(workArea: Rectangle, requestedWidth: number): Rectangle {
  const width = clampPanelWidth(requestedWidth, workArea);
  return {
    x: workArea.x + workArea.width - width,
    y: workArea.y,
    width,
    height: workArea.height,
  };
}

/** Just enough of a BrowserWindow to place it, so placement can be tested. */
export interface PanelBoundsPort {
  getBounds(): Rectangle;
  setBounds(bounds: Rectangle): void;
}

export interface DockOutcome {
  readonly wanted: Rectangle;
  readonly actual: Rectangle;
  /** False when Windows put the window somewhere other than where it was asked to. */
  readonly honoured: boolean;
}

/**
 * A frameless window comes back a couple of pixels wider than requested -- the DWM
 * border is outside the bounds Electron reports back. Only a real disagreement
 * should count as one.
 */
const PLACEMENT_TOLERANCE_PX = 8;

/**
 * Docks a window and reports whether the placement actually took.
 *
 * Setting bounds is a request, not a command. On this machine an identical launch
 * has produced both a correctly docked full-height panel and one clipped to a
 * fraction of the work area, depending on what the desktop happened to be doing at
 * the moment the window was created -- so the caller re-applies this at first paint
 * and on every show, and has something to log when the compositor disagrees.
 */
export function applyDockedBounds(
  panel: PanelBoundsPort,
  workArea: Rectangle,
  requestedWidth: number,
): DockOutcome {
  const wanted = dockedBounds(workArea, requestedWidth);
  panel.setBounds(wanted);

  const actual = panel.getBounds();
  const honoured =
    Math.abs(actual.x - wanted.x) <= PLACEMENT_TOLERANCE_PX &&
    Math.abs(actual.y - wanted.y) <= PLACEMENT_TOLERANCE_PX &&
    Math.abs(actual.width - wanted.width) <= PLACEMENT_TOLERANCE_PX &&
    Math.abs(actual.height - wanted.height) <= PLACEMENT_TOLERANCE_PX;

  return { wanted, actual, honoured };
}
