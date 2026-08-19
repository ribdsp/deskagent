import path from "node:path";
import { app } from "electron";
import type { ConfigSources } from "./load";

/**
 * Where configuration lives, on this machine, in this build.
 *
 * The only module in src/config that touches Electron -- everything else takes
 * paths as arguments, which is what lets the loader be tested against real files
 * instead of a mock filesystem.
 *
 * Two locations, in order of who is likely to be editing:
 *
 * - the user's data directory (%APPDATA%/deskagent), which survives reinstalls and
 *   is where a packaged app's profiles belong
 * - the repo root, which is where they live while developing
 */
export function resolveConfigSources(): ConfigSources {
  const userData = app.getPath("userData");
  // In dev, __dirname is .vite/build; packaged, it is inside app.asar. The repo
  // root is two levels up in dev, which is the only case where it means anything.
  const repoRoot = app.isPackaged ? process.resourcesPath : path.join(__dirname, "..", "..");

  return {
    defaultsPath: path.join(repoRoot, "config", "default.yaml"),
    profilesDir: app.isPackaged ? path.join(userData, "profiles") : path.join(repoRoot, "profiles"),
    // The repo .env first: while developing, that is the file being edited.
    envFilePaths: [path.join(repoRoot, ".env"), path.join(userData, ".env")],
  };
}
