import { z } from "zod";
import type { Rectangle } from "./geometry";

/**
 * The line protocol between the main process and the probe.
 *
 * One line out, one line back, correlated by an id. The id is not decoration: a probe
 * that answers after its request timed out would otherwise resolve the *next* question
 * with the previous answer -- a window that was in front a moment ago is exactly the kind
 * of wrong answer nobody would catch.
 *
 * Everything crossing this boundary is validated. It is a separate process whose output is
 * shaped by PowerShell's JSON conversion, which is not a promise anyone made to us.
 */

/** Told to the probe to end its loop, so it cannot also be a request id. */
export const QUIT_LINE = "quit";

const rect = z.tuple([z.number().int(), z.number().int(), z.number().int(), z.number().int()]);

const answered = z.object({
  id: z.string().min(1),
  ok: z.literal(true),
  /** Empty for a window with no caption -- common, and not an error. */
  title: z.string(),
  /** Empty when the owning process exited between the two calls. */
  process: z.string(),
  pid: z.number().int().nonnegative(),
  /** `[left, top, right, bottom]`, in DIP, as `GetWindowRect` gives it. */
  rect,
});

const refused = z.object({
  id: z.string().min(1),
  ok: z.literal(false),
  error: z.string(),
});

const probeLine = z.union([answered, refused]);

export type ProbeLine = z.infer<typeof probeLine>;

/**
 * Windows parks a minimised window at -32000,-32000 rather than reporting where it used
 * to be. That is not a coordinate anything should be drawn at, so it is named instead.
 */
const MINIMISED_EDGE = -30_000;

export interface ActiveWindow {
  readonly title: string;
  readonly process: string;
  readonly pid: number;
  /** In DIP, the same space `screen` and `BrowserWindow` use. */
  readonly bounds: Rectangle;
  /** True when the window is minimised, so `bounds` says nothing about where it is. */
  readonly isMinimised: boolean;
}

/** The request line for one question. */
export function requestLine(id: string): string {
  return `${id}\n`;
}

/**
 * Parses one line of probe output.
 *
 * Returns null for anything unrecognised rather than throwing: PowerShell can put a
 * warning or a progress record on stdout, and one stray line must not take down a probe
 * that is otherwise answering correctly.
 */
export function parseProbeLine(line: string): ProbeLine | null {
  const trimmed = line.trim();
  if (trimmed === "") return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }

  const result = probeLine.safeParse(parsed);
  return result.success ? result.data : null;
}

/** Turns an answered line into the shape the rest of the app speaks. */
export function toActiveWindow(line: Extract<ProbeLine, { ok: true }>): ActiveWindow {
  const [left, top, right, bottom] = line.rect;
  return {
    title: line.title,
    process: line.process,
    pid: line.pid,
    bounds: {
      x: left,
      y: top,
      // Clamped at zero: a rect whose right edge precedes its left is not a size, and a
      // negative width would silently invert every intersection downstream.
      width: Math.max(0, right - left),
      height: Math.max(0, bottom - top),
    },
    isMinimised: left <= MINIMISED_EDGE || top <= MINIMISED_EDGE,
  };
}
