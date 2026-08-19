import { describe, expect, it } from "vitest";
import {
  API_KEY_ENV,
  BASE_URL_ENV,
  ConfigError,
  DEFAULT_PROFILE,
  PROFILE_ENV,
  apiKeyFromEnv,
  overridesFromEnv,
  profileNameFromEnv,
} from "../../src/config/env";
import { REDACTED } from "../../src/config/secret";

describe("profileNameFromEnv", () => {
  it("falls back to the committed example profile when nothing is set", () => {
    expect(profileNameFromEnv({})).toBe(DEFAULT_PROFILE);
    expect(profileNameFromEnv({ [PROFILE_ENV]: "" })).toBe(DEFAULT_PROFILE);
    expect(profileNameFromEnv({ [PROFILE_ENV]: "   " })).toBe(DEFAULT_PROFILE);
  });

  it("accepts a plain name, trimmed", () => {
    expect(profileNameFromEnv({ [PROFILE_ENV]: " work-laptop " })).toBe("work-laptop");
    expect(profileNameFromEnv({ [PROFILE_ENV]: "profile.2_v1" })).toBe("profile.2_v1");
  });

  it.each([
    ["../../../Users/USER/.ssh/id_rsa", "traversal to a private key"],
    ["../secrets", "traversal one level up"],
    ["sub/dir", "a forward slash"],
    ["sub\\dir", "a backslash"],
    ["C:/Windows/win", "an absolute path"],
    ["..", "the parent directory itself"],
    [".", "the current directory itself"],
    ["has space", "a space, which is not in the safe set"],
    ["star*", "a glob character"],
  ])("refuses %j -- %s", (raw) => {
    // The name becomes a file path, so anything path-shaped is a file read of the
    // environment's choosing.
    expect(() => profileNameFromEnv({ [PROFILE_ENV]: raw })).toThrow(ConfigError);
  });

  it("says what a valid name looks like, and names the variable", () => {
    try {
      profileNameFromEnv({ [PROFILE_ENV]: "../etc/passwd" });
      expect.unreachable("should have thrown");
    } catch (error: unknown) {
      expect((error as Error).message).toContain(PROFILE_ENV);
      expect((error as Error).message).toContain("plain profile name");
    }
  });
});

describe("apiKeyFromEnv", () => {
  it("reads the key from the environment and wraps it so it cannot be logged", () => {
    const secret = apiKeyFromEnv({ [API_KEY_ENV]: "sk-live-4f8a2c7d9e1b3a56" });

    expect(secret.reveal()).toBe("sk-live-4f8a2c7d9e1b3a56");
    expect(`${secret}`).toBe(REDACTED);
  });

  it("trims surrounding whitespace, which a copy-paste into .env leaves behind", () => {
    expect(apiKeyFromEnv({ [API_KEY_ENV]: "  sk-live-abc  " }).reveal()).toBe("sk-live-abc");
  });

  it("treats an absent or blank key as empty rather than as an error", () => {
    // The app still starts; the UI says what is missing. See canReachProvider.
    expect(apiKeyFromEnv({}).isEmpty).toBe(true);
    expect(apiKeyFromEnv({ [API_KEY_ENV]: "   " }).isEmpty).toBe(true);
  });

  it("ignores keys named anything other than the one variable", () => {
    // There is no YAML field and no second spelling: one env var, greppable.
    expect(apiKeyFromEnv({ OPENAI_API_KEY: "sk-live-elsewhere", apiKey: "sk-live-yaml" }).isEmpty).toBe(true);
  });
});

describe("overridesFromEnv", () => {
  it("turns the base URL into a config layer ready to merge", () => {
    expect(overridesFromEnv({ [BASE_URL_ENV]: "https://env.example/v1" })).toEqual({
      provider: { baseUrl: "https://env.example/v1" },
    });
  });

  it("produces no layer at all when unset, so the profile's value survives", () => {
    // An empty string must not become `baseUrl: ""` -- that would override with junk.
    expect(overridesFromEnv({})).toEqual({});
    expect(overridesFromEnv({ [BASE_URL_ENV]: "  " })).toEqual({});
  });
});
