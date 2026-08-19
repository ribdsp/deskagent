import { describe, expect, it } from "vitest";
import { relativeTime } from "@/lib/time";

/** A fixed "now" so nothing here depends on when it runs. */
const NOW = new Date("2026-08-19T12:00:00.000Z");

function ago(ms: number): Date {
  return new Date(NOW.getTime() - ms);
}

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

describe("relativeTime", () => {
  it("says now for anything under a minute", () => {
    expect(relativeTime(ago(0), NOW)).toBe("now");
    expect(relativeTime(ago(59_000), NOW)).toBe("now");
  });

  it("counts whole minutes, then whole hours, then whole days", () => {
    expect(relativeTime(ago(MINUTE), NOW)).toBe("1m");
    expect(relativeTime(ago(59 * MINUTE), NOW)).toBe("59m");
    expect(relativeTime(ago(HOUR), NOW)).toBe("1h");
    expect(relativeTime(ago(23 * HOUR), NOW)).toBe("23h");
    expect(relativeTime(ago(DAY), NOW)).toBe("1d");
    expect(relativeTime(ago(6 * DAY), NOW)).toBe("6d");
  });

  it("switches to a date once a count of days stops meaning anything", () => {
    const older = relativeTime(ago(30 * DAY), NOW);
    expect(older).not.toMatch(/d$/);
    expect(older).toMatch(/\d/);
  });

  it("treats a timestamp from the future as now rather than as a negative age", () => {
    // Clock skew, not scheduling. "-3m ago" would be worse than saying nothing.
    expect(relativeTime(new Date(NOW.getTime() + HOUR), NOW)).toBe("now");
  });
});
