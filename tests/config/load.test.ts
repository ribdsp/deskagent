import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { API_KEY_ENV, BASE_URL_ENV, ConfigError, PROFILE_ENV } from "../../src/config/env";
import { type ConfigSources, describeMissingProviderSetup, layerEnv, loadConfig } from "../../src/config/load";

/**
 * The loader is exercised against real files, including the real config/default.yaml
 * that ships with the app -- so this suite fails if the defaults ever drift out of
 * what the schema accepts, which is the failure a mocked filesystem would hide.
 */

const REPO_ROOT = path.join(__dirname, "..", "..");
const REAL_DEFAULTS = path.join(REPO_ROOT, "config", "default.yaml");

const WORKING_PROFILE = [
  "name: written-for-humans",
  "provider:",
  "  baseUrl: https://profile.example/v1",
  "model:",
  "  chat: fixture/chat",
  "",
].join("\n");

let dir: string;

beforeEach(() => {
  dir = mkdtempSync(path.join(os.tmpdir(), "deskagent-config-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

function writeProfile(name: string, body: string): void {
  writeFileSync(path.join(dir, `${name}.yaml`), body, "utf8");
}

function sources(overrides: Partial<ConfigSources> = {}): ConfigSources {
  return { defaultsPath: REAL_DEFAULTS, profilesDir: dir, envFilePaths: [], ...overrides };
}

function expectConfigError(run: () => unknown): Error {
  try {
    run();
  } catch (error: unknown) {
    expect(error).toBeInstanceOf(ConfigError);
    return error as Error;
  }
  return expect.unreachable("expected a ConfigError");
}

describe("loadConfig precedence", () => {
  it("takes untouched values from the shipped defaults", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const { config } = loadConfig(sources(), { [PROFILE_ENV]: "fixture", [API_KEY_ENV]: "sk-live-abcdef123456" });

    expect(config.panel).toEqual({ width: 420, edge: "right", hotkey: "Alt+Space" });
    expect(config.model.temperature).toBe(0.7);
    expect(config.agent.maxCapturesPerTurn).toBe(2);
    // The one that matters most: write actions are off until a person turns them on.
    expect(config.permission.writeTier).toBe("off");
  });

  it("lets the profile override the defaults", () => {
    writeProfile("fixture", `${WORKING_PROFILE}panel:\n  width: 520\n`);

    const { config } = loadConfig(sources(), { [PROFILE_ENV]: "fixture" });

    expect(config.panel.width).toBe(520);
    expect(config.panel.edge).toBe("right");
    expect(config.provider.baseUrl).toBe("https://profile.example/v1");
  });

  it("lets the environment override the profile", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const { config } = loadConfig(sources(), {
      [PROFILE_ENV]: "fixture",
      [BASE_URL_ENV]: "https://env.example/v1",
    });

    expect(config.provider.baseUrl).toBe("https://env.example/v1");
  });

  it("decides the active profile from the environment, not from the profile's own name", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const loaded = loadConfig(sources(), { [PROFILE_ENV]: "fixture" });

    // `name:` inside the file is documentation for whoever opens it. If it counted,
    // two files could disagree about which one is loaded.
    expect(loaded.profileName).toBe("fixture");
    expect(loaded.config).not.toHaveProperty("name");
  });

  it("reads the default profile when the environment names none", () => {
    // profiles/example.yaml is the committed one, so this is the shipped path.
    const loaded = loadConfig(sources({ profilesDir: path.join(REPO_ROOT, "profiles") }), {});

    expect(loaded.profileName).toBe("example");
    expect(loaded.config.provider.baseUrl).toBe("https://api.openai.com/v1");
  });
});

describe("loadConfig and the key", () => {
  it("takes the key from the environment and never from the profile", () => {
    writeProfile("fixture", `${WORKING_PROFILE}apiKey: sk-live-from-yaml\n`);

    const loaded = loadConfig(sources(), { [PROFILE_ENV]: "fixture", [API_KEY_ENV]: "sk-live-from-env" });

    expect(loaded.apiKey.reveal()).toBe("sk-live-from-env");
    // An unknown YAML key is dropped by the schema, so a pasted key cannot ride along.
    expect(JSON.stringify(loaded.config)).not.toContain("sk-live-from-yaml");
  });

  it("reads a .env file without putting anything into process.env", () => {
    writeProfile("fixture", WORKING_PROFILE);
    const envPath = path.join(dir, ".env");
    writeFileSync(envPath, `${API_KEY_ENV}=sk-live-from-dotenv\nDESKAGENT_TEST_SENTINEL=present\n`, "utf8");

    const loaded = loadConfig(sources({ envFilePaths: [envPath] }), { [PROFILE_ENV]: "fixture" });

    expect(loaded.apiKey.reveal()).toBe("sk-live-from-dotenv");
    // Mutating the real environment would hand the key to every child process --
    // and the PowerShell window probe is spawned on every turn.
    expect(process.env.DESKAGENT_TEST_SENTINEL).toBeUndefined();
  });

  it("lets a real environment variable beat the .env file", () => {
    writeProfile("fixture", WORKING_PROFILE);
    const envPath = path.join(dir, ".env");
    writeFileSync(envPath, `${API_KEY_ENV}=sk-live-from-dotenv\n`, "utf8");

    const loaded = loadConfig(sources({ envFilePaths: [envPath] }), {
      [PROFILE_ENV]: "fixture",
      [API_KEY_ENV]: "sk-live-from-shell",
    });

    expect(loaded.apiKey.reveal()).toBe("sk-live-from-shell");
  });

  it("uses the first .env that exists and skips the ones that do not", () => {
    writeProfile("fixture", WORKING_PROFILE);
    const present = path.join(dir, "second.env");
    writeFileSync(present, `${API_KEY_ENV}=sk-live-second\n`, "utf8");

    const loaded = loadConfig(
      sources({ envFilePaths: [path.join(dir, "absent.env"), present] }),
      { [PROFILE_ENV]: "fixture" },
    );

    expect(loaded.apiKey.reveal()).toBe("sk-live-second");
  });

  it("starts without a key, and says the app cannot reach a provider", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const loaded = loadConfig(sources(), { [PROFILE_ENV]: "fixture" });

    expect(loaded.apiKey.isEmpty).toBe(true);
    expect(loaded.canReachProvider).toBe(false);
    expect(describeMissingProviderSetup(loaded)).toContain(API_KEY_ENV);
  });

  it("says which side is missing when there is a key but no chat model", () => {
    writeProfile("fixture", "provider:\n  baseUrl: https://profile.example/v1\n");

    const loaded = loadConfig(sources(), { [PROFILE_ENV]: "fixture", [API_KEY_ENV]: "sk-live-abcdef123456" });

    expect(loaded.config.model.chat).toBeNull();
    expect(loaded.canReachProvider).toBe(false);
    expect(describeMissingProviderSetup(loaded)).toContain("model.chat");
  });

  it("has nothing to report when a key and a chat model are both present", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const loaded = loadConfig(sources(), { [PROFILE_ENV]: "fixture", [API_KEY_ENV]: "sk-live-abcdef123456" });

    expect(loaded.canReachProvider).toBe(true);
    expect(describeMissingProviderSetup(loaded)).toBeNull();
  });

  it("keeps the key out of every message it produces", () => {
    const key = "sk-live-4f8a2c7d9e1b3a56";
    writeProfile("fixture", "panel:\n  width: -5\nprovider:\n  baseUrl: https://profile.example/v1\n");

    const error = expectConfigError(() =>
      loadConfig(sources(), { [PROFILE_ENV]: "fixture", [API_KEY_ENV]: key }),
    );

    expect(error.message).not.toContain(key);
  });
});

describe("loadConfig failures a person has to act on", () => {
  it("says what to do when no gateway is configured", () => {
    writeProfile("bare", "model:\n  chat: fixture/chat\n");

    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "bare" }));

    // Not "expected string, received null" -- the profile path and the env var name.
    expect(error.message).toContain("provider.baseUrl");
    expect(error.message).toContain(path.join(dir, "bare.yaml"));
    expect(error.message).toContain(BASE_URL_ENV);
  });

  it("accepts a profile that sets nothing at all when the environment supplies the gateway", () => {
    writeProfile("empty", "");

    const loaded = loadConfig(sources(), {
      [PROFILE_ENV]: "empty",
      [BASE_URL_ENV]: "https://env.example/v1",
    });

    expect(loaded.config.provider.baseUrl).toBe("https://env.example/v1");
    expect(loaded.config.model.chat).toBeNull();
  });

  it("names the profile and the path when the file is not there", () => {
    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "ghost" }));

    expect(error.message).toContain('profile "ghost"');
    expect(error.message).toContain("does not exist");
    expect(error.message).toContain(path.join(dir, "ghost.yaml"));
  });

  it("names the defaults file when the install is missing it", () => {
    writeProfile("fixture", WORKING_PROFILE);

    const error = expectConfigError(() =>
      loadConfig(sources({ defaultsPath: path.join(dir, "nope.yaml") }), { [PROFILE_ENV]: "fixture" }),
    );

    expect(error.message).toContain("config/default.yaml does not exist");
  });

  it("keeps the parser's line and column, and adds the file name", () => {
    writeProfile("broken", 'provider:\n  baseUrl: "unterminated\n');

    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "broken" }));

    expect(error.message).toContain("is not valid YAML");
    expect(error.message).toContain(path.join(dir, "broken.yaml"));
  });

  it("refuses a profile that is a list rather than a mapping", () => {
    writeProfile("list", "- one\n- two\n");

    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "list" }));

    expect(error.message).toContain("must be a YAML mapping");
  });

  it("points at the offending setting when the merged result does not validate", () => {
    writeProfile("odd", "provider:\n  baseUrl: https://profile.example/v1\nagent:\n  maxCapturesPerTurn: 99\n");

    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "odd" }));

    expect(error.message).toContain("does not make sense");
    expect(error.message).toContain("maxCapturesPerTurn");
    expect(error.message).toContain(path.join(dir, "odd.yaml"));
  });

  it("refuses a gateway that is not https, unless it is on this machine", () => {
    writeProfile("plain", "provider:\n  baseUrl: http://gateway.example/v1\n");
    writeProfile("local", "provider:\n  baseUrl: http://localhost:8080/v1\n");

    expect(expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "plain" })).message).toContain("https");
    expect(loadConfig(sources(), { [PROFILE_ENV]: "local" }).config.provider.baseUrl).toBe(
      "http://localhost:8080/v1",
    );
  });

  it("refuses a profile name that is really a path", () => {
    const error = expectConfigError(() => loadConfig(sources(), { [PROFILE_ENV]: "../../.env" }));

    expect(error.message).toContain(PROFILE_ENV);
  });
});

describe("layerEnv", () => {
  it("lets the process environment win over the file", () => {
    expect(layerEnv({ A: "file", B: "file" }, { B: "process" })).toEqual({ A: "file", B: "process" });
  });

  it("does not let an unset process variable erase the file's value", () => {
    expect(layerEnv({ A: "file" }, { A: undefined })).toEqual({ A: "file" });
  });
});
