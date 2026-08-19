import { describe, expect, it } from "vitest";
import { spawnProbe } from "../../src/desktop/probe_process";
import { createWindowProbe } from "../../src/desktop/window_probe";

/**
 * The one test here that starts a real PowerShell.
 *
 * Everything else about the probe is covered against a fake, which is faster and can force
 * failures a real process will not perform on cue. This exists because none of that would
 * notice the actual script being wrong -- a typo in the `Add-Type` block, output that is
 * not one JSON line, an id that comes back changed -- and that is precisely the part with
 * no type checker watching it.
 *
 * Deliberately lenient about *which* window it finds and whether it finds one at all: a
 * session with no interactive desktop legitimately has no foreground window, and this test
 * must not fail in CI for being right about that. What is asserted strictly is that the
 * probe answered, and that when it names a window the shape is exactly what the rest of
 * the app expects.
 */

const COLD_BUDGET_MS = 10_000;

/** Cold start measured 370-690ms and a warm answer 44ms, so this is generous by 20x. */
const WARM_BUDGET_MS = 1_000;

describe.skipIf(process.platform !== "win32")("the real window probe", () => {
  it("answers, and describes a window correctly when there is one", async () => {
    const probe = createWindowProbe(spawnProbe, COLD_BUDGET_MS);
    try {
      const result = await probe.activeWindow();

      if (!result.ok) {
        // The only acceptable failure is the honest one.
        expect(result.reason).toBe("no foreground window");
        return;
      }

      const { window } = result;
      expect(typeof window.title).toBe("string");
      expect(window.process).not.toBe("");
      expect(window.pid).toBeGreaterThan(0);
      expect(Number.isInteger(window.bounds.x)).toBe(true);
      expect(Number.isInteger(window.bounds.y)).toBe(true);
      expect(window.bounds.width).toBeGreaterThanOrEqual(0);
      expect(window.bounds.height).toBeGreaterThanOrEqual(0);
    } finally {
      probe.dispose();
    }
  }, 30_000);

  it("keeps the process, so the second answer does not pay for a start", async () => {
    const probe = createWindowProbe(spawnProbe, COLD_BUDGET_MS);
    try {
      await probe.activeWindow();

      const before = Date.now();
      const again = await probe.activeWindow();
      const elapsed = Date.now() - before;

      expect(again.ok || again.reason).toBeTruthy();
      expect(elapsed).toBeLessThan(WARM_BUDGET_MS);
    } finally {
      probe.dispose();
    }
  }, 30_000);
});
