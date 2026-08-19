/**
 * Keeping the panel above other windows.
 *
 * Measured on Electron 40.0.0 / Windows 11 build 26200, not assumed:
 *
 *   setAlwaysOnTop(true, "floating")       -> WS_EX_TOPMOST stays unset, no-op
 *   setAlwaysOnTop(true, "torn-off-menu")  -> WS_EX_TOPMOST stays unset, no-op
 *   setAlwaysOnTop(true, "pop-up-menu")    -> topmost applied
 *   setAlwaysOnTop(true, "screen-saver")   -> topmost applied
 *
 * Both no-ops report `isAlwaysOnTop() === false` immediately afterwards and
 * retrying does not help, so the level is the variable that matters. The window
 * must already be shown, and touching the z-order *before* the first paint left a
 * window that never composited at all.
 *
 * "pop-up-menu" is the lowest level that actually works, which is what a chat
 * panel should be asking for -- "screen-saver" outranks things it has no business
 * outranking.
 */

export const PANEL_Z_ORDER_LEVEL = "pop-up-menu";

export interface PinnableWindow {
  setAlwaysOnTop(flag: boolean, level: "pop-up-menu"): void;
  isAlwaysOnTop(): boolean;
}

/**
 * Asks the OS to keep `window` above ordinary windows and reports whether the
 * request stuck. Callers must handle `false`: on a machine that refuses topmost
 * the panel still works, it just gets covered, and saying so beats pretending.
 */
export function pinAboveOtherWindows(window: PinnableWindow): boolean {
  window.setAlwaysOnTop(true, PANEL_Z_ORDER_LEVEL);
  return window.isAlwaysOnTop();
}
