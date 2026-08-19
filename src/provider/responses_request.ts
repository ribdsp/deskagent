import type { Secret } from "../config/secret";
import type { ModelConfig, ProviderConfig } from "../config/schema";

/**
 * A `/v1/responses` request, assembled from config and a transcript.
 *
 * Kept separate from the code that sends it so the body can be asserted on without a
 * socket, and so the key is revealed in exactly one place: `reveal()` below, at the
 * moment the header is written. Nothing here holds the key afterwards -- the returned
 * object is short-lived and never logged.
 *
 * Field names are the gateway's (snake_case). This is the boundary where that stops.
 */

export type TurnContent =
  | { readonly kind: "text"; readonly text: string }
  /** A data URL. Pasted or dropped into the composer, or a screenshot from P2. */
  | { readonly kind: "image"; readonly dataUrl: string };

export interface TurnMessage {
  readonly role: "user" | "assistant";
  readonly content: readonly TurnContent[];
}

export interface HttpRequest {
  readonly url: string;
  readonly method: "POST";
  readonly headers: Readonly<Record<string, string>>;
  readonly body: string;
}

export interface BuildResponsesRequestOptions {
  readonly provider: ProviderConfig;
  readonly model: ModelConfig;
  readonly apiKey: Secret;
  readonly messages: readonly TurnMessage[];
  /** The system prompt. Omitted from the request when blank. */
  readonly instructions?: string;
}

/** Something about the setup makes a request impossible to build. Not a network fault. */
export class ProviderConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ProviderConfigError";
  }
}

function contentPart(role: TurnMessage["role"], part: TurnContent): Record<string, string> {
  if (part.kind === "image") return { type: "input_image", image_url: part.dataUrl };
  // The one asymmetry in the format: text the model wrote is `output_text`, text the
  // user wrote is `input_text`, and the transcript replays through here every turn.
  return { type: role === "assistant" ? "output_text" : "input_text", text: part.text };
}

export function buildResponsesRequest(options: BuildResponsesRequestOptions): HttpRequest {
  const { provider, model, apiKey, messages, instructions } = options;

  if (apiKey.isEmpty) {
    throw new ProviderConfigError("there is no API key, so the request cannot be signed");
  }
  if (model.chat === null) {
    throw new ProviderConfigError("this profile sets no model.chat, so there is nothing to ask");
  }
  if (messages.length === 0) {
    throw new ProviderConfigError("there is nothing in this turn to send");
  }
  if (messages.some((message) => message.content.length === 0)) {
    throw new ProviderConfigError("a message in this turn has no content");
  }

  const trimmedInstructions = instructions?.trim();

  const body: Record<string, unknown> = {
    model: model.chat,
    input: messages.map((message) => ({
      role: message.role,
      content: message.content.map((part) => contentPart(message.role, part)),
    })),
    stream: true,
    max_output_tokens: model.maxOutputTokens,
  };

  // Both of these are rejected outright by models that do not have the feature, so
  // "leave it out" has to be sayable. A profile pointed at a reasoning model sets
  // temperature to null; one pointed at a plain chat model sets reasoningSummary off.
  if (model.temperature !== null) body.temperature = model.temperature;
  if (model.reasoningSummary === "auto") body.reasoning = { summary: "auto" };
  if (trimmedInstructions) body.instructions = trimmedInstructions;

  return {
    // A trailing slash in a profile is a typo, not a different endpoint.
    url: `${provider.baseUrl.replace(/\/+$/, "")}/responses`,
    method: "POST",
    headers: {
      authorization: `Bearer ${apiKey.reveal()}`,
      "content-type": "application/json",
      accept: "text/event-stream",
    },
    body: JSON.stringify(body),
  };
}
