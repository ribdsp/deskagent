import { describe, expect, it } from "vitest";
import { deepMerge, mergeLayers } from "../../src/config/merge";

describe("deepMerge", () => {
  it("recurses into nested objects instead of replacing them", () => {
    const merged = deepMerge(
      { model: { chat: null, temperature: 0.7 }, panel: { width: 420 } },
      { model: { chat: "deskagent/grok-4.6" } },
    );

    expect(merged).toEqual({
      model: { chat: "deskagent/grok-4.6", temperature: 0.7 },
      panel: { width: 420 },
    });
  });

  it("replaces arrays rather than concatenating them", () => {
    // A profile narrowing fileRoots to one directory has to be able to say so.
    const merged = deepMerge({ permission: { fileRoots: ["C:/a", "C:/b"] } }, {
      permission: { fileRoots: ["C:/only"] },
    });

    expect(merged.permission).toEqual({ fileRoots: ["C:/only"] });
  });

  it("leaves the lower layer alone for keys the upper layer omits", () => {
    const merged = deepMerge({ a: 1, b: 2 }, { b: undefined });

    expect(merged).toEqual({ a: 1, b: 2 });
  });

  it("treats an explicit null as a value that overrides", () => {
    // `image: null` in a profile means "this gateway has no image model".
    const merged = deepMerge({ model: { image: "some/model" } }, { model: { image: null } });

    expect(merged.model).toEqual({ image: null });
  });

  it("does not mutate either input", () => {
    const base = { model: { chat: "a" } };
    const override = { model: { chat: "b" } };

    deepMerge(base, override);

    expect(base.model.chat).toBe("a");
    expect(override.model.chat).toBe("b");
  });

  it("replaces a scalar with an object and an object with a scalar", () => {
    expect(deepMerge({ x: 1 }, { x: { y: 2 } })).toEqual({ x: { y: 2 } });
    expect(deepMerge({ x: { y: 2 } }, { x: 1 })).toEqual({ x: 1 });
  });
});

describe("mergeLayers", () => {
  it("applies layers left to right so the last one wins", () => {
    const merged = mergeLayers(
      {} as Record<string, unknown>,
      { provider: { baseUrl: null, api: "responses" } },
      { provider: { baseUrl: "https://profile.example" } },
      { provider: { baseUrl: "https://env.example" } },
    );

    expect(merged.provider).toEqual({ baseUrl: "https://env.example", api: "responses" });
  });

  it("returns the base untouched when there are no layers", () => {
    expect(mergeLayers({ a: 1 })).toEqual({ a: 1 });
  });
});
