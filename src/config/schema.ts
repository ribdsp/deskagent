import { z } from "zod";

/**
 * The shape of the merged configuration: config/default.yaml, then the active
 * profile, then the environment.
 *
 * Everything is required here rather than defaulted, because the defaults live in
 * config/default.yaml where a person can read them. A missing key means that file
 * was edited badly, and the loader should say so instead of quietly substituting a
 * number the user never chose.
 */

/**
 * `off` in YAML.
 *
 * The `yaml` package implements YAML 1.2, where bare `off` is the string "off".
 * YAML 1.1 parsers (js-yaml's default) make it boolean false. Accepting false as
 * "off" means swapping parsers degrades towards *less* permission rather than
 * throwing on a config that reads perfectly well to a human. `true` gets no such
 * alias: nothing should be able to grant a tier by accident.
 */
const offAlias = <T extends readonly [string, ...string[]]>(values: T) =>
  z.preprocess((raw) => (raw === false ? "off" : raw), z.enum(values));

export const panelSchema = z.object({
  width: z.number().int().positive(),
  edge: z.literal("right"),
  hotkey: z.string().min(1),
});

export const modelSchema = z.object({
  // Null is a real answer: "this gateway has no model for that", which switches the
  // matching feature off with a visible reason rather than failing mid-request.
  chat: z.string().min(1).nullable(),
  transcribe: z.string().min(1).nullable(),
  speak: z.string().min(1).nullable(),
  image: z.string().min(1).nullable(),
  video: z.string().min(1).nullable(),
  // Null means "do not send it". Reasoning models reject `temperature` outright, so a
  // profile pointed at one has to be able to leave it out rather than pick a number.
  temperature: z.number().min(0).max(2).nullable(),
  maxOutputTokens: z.number().int().positive(),
  reasoningSummary: z.enum(["auto", "off"]),
});

export const agentSchema = z.object({
  // The ceiling that keeps a screen-heavy turn affordable. Zero is legitimate: it
  // means this install never screenshots.
  maxCapturesPerTurn: z.number().int().min(0).max(10),
  captureMaxEdge: z.number().int().min(256).max(4096),
  maxToolCallsPerTurn: z.number().int().min(1).max(64),
});

export const permissionSchema = z.object({
  readTier: offAlias(["off", "ask"]),
  // No "always" here by design. A write tier that can be pre-approved in a config
  // file is a write tier with no confirmation step.
  writeTier: offAlias(["off", "ask"]),
  panicHotkey: z.string().min(1),
  fileRoots: z.array(z.string().min(1)),
  processBlocklist: z.array(z.string().min(1)),
  privacyZones: z.array(
    z.object({
      x: z.number().int(),
      y: z.number().int(),
      width: z.number().int().positive(),
      height: z.number().int().positive(),
    }),
  ),
});

export const featureSchema = z.object({
  webSearch: z.boolean(),
  imageGeneration: z.boolean(),
  videoGeneration: z.boolean(),
  mcp: z.boolean(),
  skills: z.boolean(),
  readAloud: z.boolean(),
});

export const storageSchema = z.object({
  keepCaptures: z.boolean(),
  historyLimitTurns: z.number().int().min(1),
});

export const providerSchema = z.object({
  // http is rejected: the key travels on this connection.
  baseUrl: z
    .string()
    .url()
    .refine((value) => value.startsWith("https://") || value.startsWith("http://localhost"), {
      message: "must be https, or http://localhost for a gateway on this machine",
    }),
  api: z.enum(["responses", "chat_completions"]),
  timeoutMs: z.number().int().min(1000).max(600000),
});

export const configSchema = z.object({
  panel: panelSchema,
  model: modelSchema,
  agent: agentSchema,
  permission: permissionSchema,
  features: featureSchema,
  storage: storageSchema,
  provider: providerSchema,
});

export type PanelConfig = z.infer<typeof panelSchema>;
export type ModelConfig = z.infer<typeof modelSchema>;
export type AgentConfig = z.infer<typeof agentSchema>;
export type PermissionConfig = z.infer<typeof permissionSchema>;
export type FeatureConfig = z.infer<typeof featureSchema>;
export type StorageConfig = z.infer<typeof storageSchema>;
export type ProviderConfig = z.infer<typeof providerSchema>;
export type Config = z.infer<typeof configSchema>;
