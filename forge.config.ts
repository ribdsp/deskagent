import { MakerSquirrel } from "@electron-forge/maker-squirrel";
import { MakerZIP } from "@electron-forge/maker-zip";
import { AutoUnpackNativesPlugin } from "@electron-forge/plugin-auto-unpack-natives";
import { FusesPlugin } from "@electron-forge/plugin-fuses";
import { VitePlugin } from "@electron-forge/plugin-vite";
import type { ForgeConfig } from "@electron-forge/shared-types";
import { FuseV1Options, FuseVersion } from "@electron/fuses";

/**
 * The modules that have to reach the packaged app as files rather than as bundled
 * code.
 *
 * `better-sqlite3` is external in `vite.main.config.mts` because bundling a native
 * module breaks the binding lookup, so `main.js` calls `require("better-sqlite3")` at
 * runtime and the folder has to be there. `bindings` is what performs that lookup and
 * `file-uri-to-path` is what `bindings` needs; `prebuild-install` is install-time
 * only and is deliberately absent.
 *
 * Keep this in step with `external` in `vite.main.config.mts`: a module that is
 * external there and missing here is a packaged app that dies on launch.
 */
const NATIVE_RUNTIME_MODULES = ["better-sqlite3", "bindings", "file-uri-to-path"];

/**
 * True for paths the packaged app needs at runtime.
 *
 * The Vite plugin's own filter keeps `/.vite` and drops everything else, which is
 * correct for bundled code and fatal for the modules above -- the build came out with
 * no `node_modules` at all and failed with "Cannot find module 'better-sqlite3'"
 * before a window existed. Setting `ignore` to a function replaces that filter
 * without the warning the plugin prints for non-function values.
 *
 * Paths arrive rooted at `/` with forward slashes on every platform, and directories
 * are filtered too: `/node_modules` itself has to be kept or nothing underneath it is
 * ever visited.
 */
function isNeededWhenPackaged(file: string): boolean {
  if (file.startsWith("/.vite")) return true;
  if (file === "/package.json") return true;
  if (file === "/node_modules") return true;

  const moduleName = file.match(/^\/node_modules\/([^/]+)/)?.[1];
  return moduleName !== undefined && NATIVE_RUNTIME_MODULES.includes(moduleName);
}

const config: ForgeConfig = {
  packagerConfig: {
    asar: true,
    name: "deskagent",
    ignore: (file) => (file === "" ? false : !isNeededWhenPackaged(file)),
    // Read at startup from `process.resourcesPath` once packaged, so it has to sit
    // outside the asar. Without it the packaged app dies in `loadConfig` before a
    // window exists, with only an error box to show for itself.
    //
    // Deliberately not `profiles`: a profile can name a private gateway, and the
    // packaged app reads profiles from userData for exactly that reason.
    extraResource: ["config"],
  },
  rebuildConfig: {},
  makers: [new MakerSquirrel({}), new MakerZIP({}, ["darwin"])],
  plugins: [
    new AutoUnpackNativesPlugin({}),
    new VitePlugin({
      build: [
        { entry: "src/main.ts", config: "vite.main.config.mts", target: "main" },
        {
          entry: "src/preload.ts",
          config: "vite.preload.config.mts",
          target: "preload",
        },
      ],
      renderer: [{ name: "main_window", config: "vite.renderer.config.mts" }],
    }),
    // The renderer displays markdown and code the model wrote, so the process
    // that runs it gets no more power than it needs.
    new FusesPlugin({
      version: FuseVersion.V1,
      [FuseV1Options.RunAsNode]: false,
      [FuseV1Options.EnableCookieEncryption]: true,
      [FuseV1Options.EnableNodeOptionsEnvironmentVariable]: false,
      [FuseV1Options.EnableNodeCliInspectArguments]: false,
      [FuseV1Options.EnableEmbeddedAsarIntegrityValidation]: true,
      [FuseV1Options.OnlyLoadAppFromAsar]: true,
    }),
  ],
};

export default config;
