import type { Plain } from "./merge";
import { Secret } from "./secret";

/**
 * The environment layer: which profile to load, the key, and the one override that
 * is genuinely useful to set per-machine.
 *
 * Deliberately not a generic `DESKAGENT_ANYTHING__NESTED__KEY` mapper. A small
 * fixed list is greppable, documentable in .env.example, and cannot be used to
 * reach a setting the UI has no way to show.
 */

export const PROFILE_ENV = "DESKAGENT_PROFILE";
export const API_KEY_ENV = "DESKAGENT_API_KEY";
export const BASE_URL_ENV = "DESKAGENT_BASE_URL";

export const DEFAULT_PROFILE = "example";

export type EnvRecord = Readonly<Record<string, string | undefined>>;

/** Profile names become a file path, so they get the treatment a path deserves. */
const SAFE_PROFILE_NAME = /^[a-zA-Z0-9._-]+$/;

export class ConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConfigError";
  }
}

export function profileNameFromEnv(env: EnvRecord): string {
  const raw = env[PROFILE_ENV]?.trim();
  if (!raw) return DEFAULT_PROFILE;

  // `DESKAGENT_PROFILE=../../../Users/USER/.ssh/id_rsa` would otherwise be a file
  // read of the loader's choosing. Names only; no separators, no traversal.
  if (!SAFE_PROFILE_NAME.test(raw) || raw === "." || raw === "..") {
    throw new ConfigError(
      `${PROFILE_ENV} must be a plain profile name (letters, digits, dot, dash, underscore) -- got something that looks like a path`,
    );
  }

  return raw;
}

/**
 * The key, straight from the environment and nowhere else.
 *
 * There is no config file field for it on purpose: a key in YAML is a key that
 * gets committed, pasted into an issue, or synced to a backup. An absent key is
 * not an error here -- the app starts, shows what is missing, and lets the rest of
 * the UI work.
 */
export function apiKeyFromEnv(env: EnvRecord): Secret {
  return new Secret(env[API_KEY_ENV]?.trim() ?? "");
}

/** Environment overrides as a config layer, ready to merge over the profile. */
export function overridesFromEnv(env: EnvRecord): Plain {
  const baseUrl = env[BASE_URL_ENV]?.trim();
  if (!baseUrl) return {};
  return { provider: { baseUrl } };
}
