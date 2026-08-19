import { describe, expect, it } from "vitest";
import { grammarFor, highlight } from "@/renderer/highlight";

/**
 * Highlighting is decoration, so the contract is narrow: real tokens for a language it
 * knows, and null -- never a throw -- for everything else. The wiring is worth a test of
 * its own because a wrong grammar subpath fails at runtime, inside a panel, on the first
 * code block a model happens to write.
 */

describe("grammarFor", () => {
  it("resolves the labels people actually type", () => {
    expect(grammarFor("ts")).toBe("typescript");
    expect(grammarFor("PY")).toBe("python");
    expect(grammarFor(" sh ")).toBe("bash");
    expect(grammarFor("c++")).toBe("cpp");
  });

  it("has nothing for a bare fence or a language it does not carry", () => {
    expect(grammarFor("")).toBeNull();
    expect(grammarFor("   ")).toBeNull();
    expect(grammarFor("brainfuck")).toBeNull();
  });
});

describe("highlight", () => {
  it("returns coloured tokens, one list per line", async () => {
    const lines = await highlight("const x = 1;\nlet y = x;", "ts");

    expect(lines).toHaveLength(2);
    expect(lines?.[0]?.map((token) => token.content).join("")).toBe("const x = 1;");
    // Something in that line has to be coloured, or the theme never loaded.
    expect(lines?.[0]?.some((token) => typeof token.color === "string")).toBe(true);
  });

  it("keeps blank lines as blank lines", async () => {
    const lines = await highlight("a = 1\n\nb = 2", "python");

    expect(lines).toHaveLength(3);
    expect(lines?.[1]).toEqual([]);
  });

  it("answers null for a language it cannot highlight, rather than throwing", async () => {
    await expect(highlight("~~~", "brainfuck")).resolves.toBeNull();
    await expect(highlight("plain text", "")).resolves.toBeNull();
  });
});
