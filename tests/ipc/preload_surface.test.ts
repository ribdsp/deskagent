import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CHANNELS } from "../../src/ipc/channel_names";

/**
 * What the preload script is allowed to be.
 *
 * It is the only code that runs with a foot in both worlds, so its contents are a
 * security property rather than a style preference. Two things matter, and neither is
 * visible from inside the module itself: nothing that handles the API key can be
 * reachable from here, and no channel can exist without a contract.
 *
 * This reads the source as text. A regex is not a parser, so the assertions are
 * deliberately coarse -- they catch the mistake of *adding* something, which is the
 * mistake that gets made.
 */

const PRELOAD = readFileSync(path.join(__dirname, "..", "..", "src", "preload.ts"), "utf8");

/**
 * The source with its comments removed.
 *
 * Needed because the comments explain the rules -- "hides, never quits" -- and a scan
 * for a forbidden word would otherwise trip on the sentence forbidding it.
 */
const PRELOAD_CODE = PRELOAD.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");

/**
 * Modules the preload bundle may actually contain.
 *
 * `import type` is erased before bundling, so type-only imports from anywhere are
 * fine; these are the ones that survive into the shipped file.
 */
const ALLOWED_VALUE_IMPORTS = new Set(["electron", "./ipc/channel_names"]);

/** Every `import ... from "x"` that is not `import type`. */
function valueImports(source: string): string[] {
  const found: string[] = [];
  const pattern = /^import\s+(?!type\s)([\s\S]*?)from\s+"([^"]+)"/gm;
  for (const match of source.matchAll(pattern)) {
    found.push(match[2] as string);
  }
  return found;
}

describe("preload", () => {
  it("imports nothing at runtime beyond electron and the channel names", () => {
    // Anything else -- the store, the provider, the config -- would put code that
    // touches the API key one `require` away from a sandboxed renderer.
    const unexpected = valueImports(PRELOAD).filter((from) => !ALLOWED_VALUE_IMPORTS.has(from));

    expect(unexpected).toEqual([]);
  });

  it("finds the imports at all, so a broken pattern cannot pass silently", () => {
    expect(valueImports(PRELOAD)).toContain("electron");
  });

  it("never names a channel as a literal, so every channel has a contract", () => {
    // A string typed straight into an invoke() is a channel with no zod schema behind
    // it, which is how an unvalidated payload gets into the main process.
    expect(PRELOAD_CODE).not.toMatch(/ipcRenderer\.\w+\(\s*["'`]/);
  });

  it("exposes exactly one object on the window", () => {
    expect(PRELOAD_CODE.match(/exposeInMainWorld/g)).toHaveLength(1);
  });

  it("gives the renderer no way to end the session", () => {
    // Quitting belongs to the tray. A hidden panel with a live turn is the whole
    // design, and a quit channel would let a page script undo it. Nothing here can
    // reach one, because every channel comes from CHANNELS and none of those quit.
    expect(PRELOAD_CODE).not.toMatch(/quit/i);
    expect(Object.values(CHANNELS).filter((name) => /quit/i.test(name))).toEqual([]);
  });

  it("uses every chat channel it declares", () => {
    // A declared-but-unwired channel reads as capability the renderer does not have.
    const chatChannels = Object.entries(CHANNELS).filter(([key]) => key.startsWith("chat"));

    expect(chatChannels.length).toBeGreaterThan(0);
    for (const [key] of chatChannels) {
      expect(PRELOAD_CODE).toContain(`CHANNELS.${key}`);
    }
  });

  it("hands the renderer no ipc event object", () => {
    // The event carries `sender`, a handle back into the window. Listeners get the
    // payload and nothing else.
    expect(PRELOAD_CODE).toMatch(/_event/);
    expect(PRELOAD_CODE).not.toMatch(/listener\(\s*event/);
  });
});
