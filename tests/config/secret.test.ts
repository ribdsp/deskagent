import { inspect } from "node:util";
import { describe, expect, it } from "vitest";
import { REDACTED, Secret } from "../../src/config/secret";

/**
 * Each test here stands in for one real way a key escapes: a log line, a serialised
 * config, a string built with `+` or a template literal, an error message.
 */

const KEY = "sk-live-4f8a2c7d9e1b3a56";

describe("Secret", () => {
  it("gives the value back only when asked directly", () => {
    expect(new Secret(KEY).reveal()).toBe(KEY);
  });

  it("does not appear in JSON.stringify, at any depth", () => {
    const serialised = JSON.stringify({ provider: { apiKey: new Secret(KEY) }, other: 1 });

    expect(serialised).not.toContain(KEY);
    expect(serialised).toContain(REDACTED);
  });

  it("does not appear in a template literal or a string concatenation", () => {
    const secret = new Secret(KEY);

    expect(`key=${secret}`).toBe(`key=${REDACTED}`);
    // eslint-disable-next-line @typescript-eslint/restrict-plus-operands -- the point of the test
    expect(`${"key=" + String(secret)}`).toBe(`key=${REDACTED}`);
    expect(String(secret)).toBe(REDACTED);
  });

  it("does not appear in the formatting console.log uses, at any depth", () => {
    const secret = new Secret(KEY);

    // console.log formats through util.inspect, which ignores toString() -- so the
    // inspect hook is the one that matters, and inspect is what to assert against
    // (a stdout spy would miss it: the test runner replaces console first).
    const direct = inspect(secret);
    const nested = inspect({ provider: { apiKey: secret } }, { depth: null });

    expect(direct).not.toContain(KEY);
    expect(direct).toContain(REDACTED);
    expect(nested).not.toContain(KEY);
    expect(nested).toContain(REDACTED);
  });

  it("does not appear when something walks its properties looking for strings", () => {
    const secret = new Secret(KEY);

    // A logger that flattens objects, a crash reporter, an IPC serialiser: all of
    // them enumerate. The value lives in a private field, so there is nothing to find.
    expect(inspect(secret, { showHidden: true })).not.toContain(KEY);
    expect(JSON.stringify({ ...secret })).not.toContain(KEY);
  });

  it("does not appear in an Error message built from it", () => {
    const error = new Error(`request rejected with ${new Secret(KEY)}`);

    expect(error.message).not.toContain(KEY);
  });

  it("hints at long keys so a person can tell which one is loaded", () => {
    const hint = new Secret(KEY).hint();

    expect(hint).toBe("sk-liv...3a56");
    expect(KEY).not.toContain(hint);
  });

  it("refuses to hint at a short value, where a prefix would be most of it", () => {
    expect(new Secret("sk-tiny-123").hint()).toBe(REDACTED);
  });

  it("knows when it is empty", () => {
    expect(new Secret("").isEmpty).toBe(true);
    expect(new Secret(KEY).isEmpty).toBe(false);
  });

  it("keeps the value off the object's own enumerable properties", () => {
    const secret = new Secret(KEY);

    // Object.entries / spread / structuredClone-style copying must find nothing.
    expect(Object.keys(secret)).toEqual([]);
    expect(Object.values({ ...secret })).toEqual([]);
    expect(JSON.stringify(Object.getOwnPropertyNames(secret))).not.toContain(KEY);
  });
});
