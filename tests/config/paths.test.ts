import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Where a build looks for its configuration.
 *
 * This is the one thing in the app whose failure mode is invisible until someone
 * double-clicks a packaged exe: the dev app reads the repo, the packaged app reads
 * somewhere else entirely, and until now no test ran the packaged path. Getting it
 * wrong produces "config/default.yaml does not exist" in an error box, before a window
 * exists to say anything better.
 *
 * The privacy half matters just as much. A profile may name a private gateway, so the
 * packaged app reads profiles from the user's data directory -- never from inside the
 * build, where a `profiles/` copy would be shipped to everyone.
 */

/** Absolute on any platform, and no drive-letter joining traps. */
const USER_DATA = path.resolve("fake-machine", "AppData", "Roaming", "deskagent");
const PACKAGED_RESOURCES = path.resolve("fake-machine", "Program Files", "deskagent", "resources");

const fakeApp = {
  isPackaged: false,
  getPath: (name: string) => (name === "userData" ? USER_DATA : `unexpected:${name}`),
};

vi.mock("electron", () => ({ app: fakeApp }));

/**
 * `paths.ts` computes the repo root two levels up from its own directory. This file is
 * also two deep, so the same expression gives the same answer -- which is why the
 * expectations below are written relative to here rather than hardcoded.
 */
const REPO_ROOT = path.join(__dirname, "..", "..");

const { resolveConfigSources } = await import("../../src/config/paths");

const realResourcesPath: string | undefined = process.resourcesPath;

beforeEach(() => {
  fakeApp.isPackaged = false;
});

afterEach(() => {
  // Node has no resourcesPath; Electron does. Whatever it was, it goes back.
  if (realResourcesPath === undefined) {
    delete (process as { resourcesPath?: string }).resourcesPath;
  } else {
    (process as { resourcesPath?: string }).resourcesPath = realResourcesPath;
  }
});

function asPackaged(): ReturnType<typeof resolveConfigSources> {
  fakeApp.isPackaged = true;
  (process as { resourcesPath?: string }).resourcesPath = PACKAGED_RESOURCES;
  return resolveConfigSources();
}

async function packagerConfig() {
  const { default: forgeConfig } = await import("../../forge.config");
  return forgeConfig.packagerConfig ?? {};
}

/**
 * The packager's copy filter, as a predicate for "does this file reach the build".
 *
 * Paths arrive rooted at `/` with forward slashes. `ignore` says what to leave out,
 * so this inverts it -- the tests below read better asking what ships.
 */
async function shipsFile(file: string): Promise<boolean> {
  const { ignore } = await packagerConfig();

  if (typeof ignore !== "function") {
    throw new Error(`packagerConfig.ignore must be a function, got ${typeof ignore}`);
  }
  return !ignore(file);
}

describe("resolveConfigSources, developing", () => {
  it("reads the repo the developer is editing", () => {
    const sources = resolveConfigSources();

    expect(sources.defaultsPath).toBe(path.join(REPO_ROOT, "config", "default.yaml"));
    expect(sources.profilesDir).toBe(path.join(REPO_ROOT, "profiles"));
  });

  it("prefers the repo .env over the installed one, since that is the file being edited", () => {
    const sources = resolveConfigSources();

    expect(sources.envFilePaths[0]).toBe(path.join(REPO_ROOT, ".env"));
    expect(sources.envFilePaths[1]).toBe(path.join(USER_DATA, ".env"));
  });
});

describe("resolveConfigSources, packaged", () => {
  it("reads defaults out of the build's resources", () => {
    expect(asPackaged().defaultsPath).toBe(
      path.join(PACKAGED_RESOURCES, "config", "default.yaml"),
    );
  });

  it("keeps profiles in the user's data directory, not inside the build", () => {
    const sources = asPackaged();

    expect(sources.profilesDir).toBe(path.join(USER_DATA, "profiles"));
    // The point of that: a private profile cannot be shipped to anyone.
    expect(sources.profilesDir.startsWith(PACKAGED_RESOURCES)).toBe(false);
  });

  it("finds the key in the user's data directory", () => {
    // The repo path is still tried first and simply does not exist on an installed
    // machine, which is what lets one ordered list serve both builds.
    expect(asPackaged().envFilePaths).toContain(path.join(USER_DATA, ".env"));
  });
});

describe("what the packager ships", () => {
  it("ships the config directory, or the packaged app cannot start", async () => {
    expect((await packagerConfig()).extraResource).toContain("config");
  });

  it("does not ship profiles, which is how a private gateway stays private", async () => {
    const shipped = [...((await packagerConfig()).extraResource ?? [])].map(String);

    expect(shipped.some((entry) => entry.includes("profiles"))).toBe(false);
  });

  it("does not ship a .env, which a packaged app would read in preference to the user's", async () => {
    // `resources/.env` is first on the packaged search list, so one shipped by
    // accident would quietly outrank the key in %APPDATA% -- and be readable by
    // anyone who unzipped the build.
    const shipped = [...((await packagerConfig()).extraResource ?? [])].map(String);

    expect(shipped.some((entry) => entry.includes(".env"))).toBe(false);
  });

  it("has the file the packaged app will go looking for", async () => {
    // A rename of config/default.yaml would otherwise pass every test above.
    const { existsSync } = await import("node:fs");

    expect(existsSync(resolveConfigSources().defaultsPath)).toBe(true);
  });
});

/**
 * What the copy filter keeps.
 *
 * The Vite plugin's default filter keeps `/.vite` and nothing else, which produced a
 * build with no `node_modules` at all: it died on launch with "Cannot find module
 * 'better-sqlite3'" -- in a native error box, before any window, because the module is
 * required while the history database opens. These tests are the reason that cannot
 * come back quietly.
 */
describe("the packager's copy filter", () => {
  it("ships the bundles", async () => {
    await expect(shipsFile("/.vite/build/main.js")).resolves.toBe(true);
  });

  it("ships the native module and the binding it loads through", async () => {
    await expect(shipsFile("/node_modules/better-sqlite3/lib/index.js")).resolves.toBe(true);
    await expect(
      shipsFile("/node_modules/better-sqlite3/build/Release/better_sqlite3.node"),
    ).resolves.toBe(true);
    await expect(shipsFile("/node_modules/bindings/bindings.js")).resolves.toBe(true);
    await expect(shipsFile("/node_modules/file-uri-to-path/index.js")).resolves.toBe(true);
  });

  it("ships node_modules itself, or nothing underneath it is ever reached", async () => {
    // The filter runs on directories too. This is one entry away from shipping a
    // build whose native module is missing again.
    await expect(shipsFile("/node_modules")).resolves.toBe(true);
  });

  it("leaves out the contents of dependencies the bundler already inlined", async () => {
    // Their directories still ship: the packager's pruner decides module roots on its
    // own and never consults `ignore` (copy-filter.js, `isModule` branch). What this
    // filter prevents is a second copy of every file inside them.
    await expect(shipsFile("/node_modules/react/index.js")).resolves.toBe(false);
    await expect(shipsFile("/node_modules/shiki/dist/index.mjs")).resolves.toBe(false);
  });

  it("leaves out the secrets, which is the whole reason this filter is read carefully", async () => {
    // Both live in the repo root while developing. A packaged build has no business
    // carrying either: it reads the key and the profiles from the user's data
    // directory, and anything copied in here is readable by whoever unzips the build.
    await expect(shipsFile("/.env")).resolves.toBe(false);
    await expect(shipsFile("/profiles")).resolves.toBe(false);
    await expect(shipsFile("/profiles/example.yaml")).resolves.toBe(false);
  });

  it("leaves out sources and tests", async () => {
    await expect(shipsFile("/src/main.ts")).resolves.toBe(false);
    await expect(shipsFile("/tests/config/paths.test.ts")).resolves.toBe(false);
  });

  it("ships every module the main bundle leaves external", async () => {
    // The failure this catches: a second native module gets added to `external` in
    // vite.main.config.mts, the bundle stops containing it, and the packager is
    // never told to ship it. Same error box, different module name.
    const { builtinModules } = await import("node:module");
    const { default: mainConfig } = await import("../../vite.main.config.mts");

    const external = (mainConfig as { build?: { rollupOptions?: { external?: unknown } } }).build
      ?.rollupOptions?.external;
    expect(Array.isArray(external)).toBe(true);

    const builtins = new Set(builtinModules.flatMap((name) => [name, `node:${name}`]));
    const bundledFromDisk = (external as string[]).filter((name) => !builtins.has(name));
    expect(bundledFromDisk.length).toBeGreaterThan(0);

    for (const name of bundledFromDisk) {
      await expect(shipsFile(`/node_modules/${name}/package.json`)).resolves.toBe(true);
    }
  });
});
