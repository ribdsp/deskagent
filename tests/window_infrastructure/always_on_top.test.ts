import { describe, expect, it, vi } from "vitest";
import { PANEL_Z_ORDER_LEVEL, pinAboveOtherWindows } from "@/window_infrastructure/always_on_top";

function fakeWindow(topmostSticks: boolean) {
  let onTop = false;
  return {
    levels: [] as string[],
    setAlwaysOnTop(flag: boolean, level: "pop-up-menu") {
      this.levels.push(level);
      onTop = flag && topmostSticks;
    },
    isAlwaysOnTop: () => onTop,
  };
}

describe("pinAboveOtherWindows", () => {
  it("asks for the one z-order level that actually applies topmost on Electron 40", () => {
    // Regression guard for a measured no-op: "floating" and "torn-off-menu" leave
    // WS_EX_TOPMOST unset on Windows 11 26200, so the panel silently ends up
    // underneath the browser. If someone "tidies" this back to "floating", this
    // test is the alarm.
    const window = fakeWindow(true);
    pinAboveOtherWindows(window);
    expect(window.levels).toEqual(["pop-up-menu"]);
    expect(PANEL_Z_ORDER_LEVEL).toBe("pop-up-menu");
  });

  it("reports success when the request sticks", () => {
    expect(pinAboveOtherWindows(fakeWindow(true))).toBe(true);
  });

  it("reports failure instead of assuming, when the OS refuses", () => {
    const refusing = fakeWindow(false);
    expect(pinAboveOtherWindows(refusing)).toBe(false);
  });

  it("reads the window back rather than trusting the call", () => {
    const isAlwaysOnTop = vi.fn(() => true);
    pinAboveOtherWindows({ setAlwaysOnTop: () => undefined, isAlwaysOnTop });
    expect(isAlwaysOnTop).toHaveBeenCalled();
  });
});
