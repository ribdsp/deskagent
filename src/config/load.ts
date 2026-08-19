import { readFileSync } from "node:fs";
import path from "node:path";
import dotenv from "dotenv";
import { parse as parseYaml } from "yaml";
import { z } from "zod";
import {
  API_KEY_ENV,
  BASE_URL_ENV,
  ConfigError,
  type EnvRecord,
  apiKeyFromEnv,
  overridesFromEnv,
  profileNameFromEnv,
} from "./env";
import { type Plain, mergeLayers } from "./merge";
import { type Config, configSchema } from "./schema";
import type { Secret } from "./secret";

/**
 * Startup configuration, assembled in one place.
 *
 * Precedence, lowest to highest: config/default.yaml -> profiles/<name>.yaml ->
 * environment. Everything is read synchronously during `app.whenReady()`; there is
 * no point starting a window before we know whether we can talk to a gateway.
 *
 * File paths are arguments rather than resolved in here, so the tests exercise the
 * real loader against real fixture files instead of a mock of it.
 */

export interface ConfigSources {
  /** config/default.yaml -- committed, no endpoints, no keys. */
  readonly defaultsPath: string;
  /** Directory holding <profile>.yaml. Only example.yaml is committed. */
  readonly profilesDir: string;
  /** .env files, tried in order; the first that exists is used. */
  readonly envFilePaths: readonly string[];
}

export interface LoadedConfig {
  readonly profileName: string;
  readonly config: Config;
  /** Never a plain string, so it cannot be logged by accident. */
  readonly apiKey: Secret;
  /** True when the app can actually reach a model. The UI says so when false. */
  readonly canReachProvider: boolean;
}

function readYamlFile(filePath: string, role: string): Plain {
  let text: string;
  try {
    text = readFileSync(filePath, "utf8");
  } catch (error: unknown) {
    const reason = (error as { code?: string }).code === "ENOENT" ? "does not exist" : "cannot be read";
    throw new ConfigError(`${role} ${reason}: ${filePath}`);
  }

  let parsed: unknown;
  try {
    parsed = parseYaml(text);
  } catch (error: unknown) {
    // The YAML parser's message includes the line and column, which is the whole
    // value of it; the file name it does not know, so add that.
    const detail = error instanceof Error ? error.message : String(error);
    throw new ConfigError(`${role} is not valid YAML: ${filePath}\n${detail}`);
  }

  if (parsed === null || parsed === undefined) return {};
  if (typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new ConfigError(`${role} must be a YAML mapping: ${filePath}`);
  }

  return parsed as Plain;
}

/**
 * Reads the first .env that exists, without touching process.env.
 *
 * Mutating the real environment would leak the key into every child process this
 * app ever spawns -- and P2 spawns a PowerShell helper on every turn.
 */
function readEnvFiles(envFilePaths: readonly string[]): EnvRecord {
  for (const filePath of envFilePaths) {
    try {
      return dotenv.parse(readFileSync(filePath, "utf8"));
    } catch (error: unknown) {
      if ((error as { code?: string }).code === "ENOENT") continue;
      throw new ConfigError(`.env cannot be read: ${filePath}`);
    }
  }
  return {};
}

/** A real environment variable beats a .env file, as everyone expects. */
export function layerEnv(fromFile: EnvRecord, fromProcess: EnvRecord): EnvRecord {
  const merged: Record<string, string | undefined> = { ...fromFile };
  for (const [key, value] of Object.entries(fromProcess)) {
    if (value !== undefined) merged[key] = value;
  }
  return merged;
}

function describeValidationFailure(error: z.ZodError, profilePath: string): string {
  const detail = z.prettifyError(error);
  return [
    "the merged configuration does not make sense:",
    detail,
    "",
    `defaults: config/default.yaml    profile: ${profilePath}`,
  ].join("\n");
}

export function loadConfig(sources: ConfigSources, processEnv: EnvRecord): LoadedConfig {
  const env = layerEnv(readEnvFiles(sources.envFilePaths), processEnv);

  const profileName = profileNameFromEnv(env);
  const profilePath = path.join(sources.profilesDir, `${profileName}.yaml`);

  const defaults = readYamlFile(sources.defaultsPath, "config/default.yaml");
  const profile = readYamlFile(profilePath, `profile "${profileName}"`);

  // The profile's own `name` is documentation for whoever opens the file; the
  // active profile is decided by the environment, so it is dropped here rather
  // than merged into something that could disagree with it.
  const { name: _ignoredProfileName, ...profileLayer } = profile;

  const merged = mergeLayers({} as Plain, defaults, profileLayer, overridesFromEnv(env));

  // Checked before zod, because "provider.baseUrl: expected string, received null"
  // does not tell anyone what to do about it.
  const provider = merged.provider as Plain | undefined;
  if (!provider?.baseUrl) {
    throw new ConfigError(
      [
        `no gateway to talk to: profile "${profileName}" does not set provider.baseUrl`,
        `set it in ${profilePath}, or export ${BASE_URL_ENV}`,
      ].join("\n"),
    );
  }

  const parsed = configSchema.safeParse(merged);
  if (!parsed.success) {
    throw new ConfigError(describeValidationFailure(parsed.error, profilePath));
  }

  const apiKey = apiKeyFromEnv(env);

  return {
    profileName,
    config: parsed.data,
    apiKey,
    canReachProvider: !apiKey.isEmpty && parsed.data.model.chat !== null,
  };
}

/** What to tell the user when `canReachProvider` is false. Never includes the key. */
export function describeMissingProviderSetup(loaded: LoadedConfig): string | null {
  if (loaded.canReachProvider) return null;
  if (loaded.apiKey.isEmpty) return `${API_KEY_ENV} is not set, so there is no way to sign a request`;
  return `profile "${loaded.profileName}" has no model.chat, so there is no model to send it to`;
}
