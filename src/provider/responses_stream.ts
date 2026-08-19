import { z } from "zod";
import type { SseEvent } from "./sse";

/**
 * The `/v1/responses` event stream, read as something this app can act on.
 *
 * The framing layer (`sse.ts`) knows where an event ends; this one knows what it
 * means. Only the events a chat turn needs are understood -- anything else the
 * gateway sends is ignored on purpose, because a provider adding an event must not
 * break the app on somebody else's upgrade.
 *
 * Two kinds of bad news, kept apart deliberately:
 *  - a turn the gateway itself failed arrives as a `failed` event, because the
 *    transport worked and the user should read the reason;
 *  - a stream that breaks its own protocol -- unparseable payload, a delta with no
 *    text, an end with no terminal event -- throws `ProviderStreamError`, because
 *    there is nothing to show and pretending otherwise loses part of an answer.
 */

export interface TokenUsage {
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly totalTokens: number;
}

export type TurnEvent =
  | { readonly kind: "started"; readonly responseId: string }
  | { readonly kind: "reasoning_delta"; readonly text: string }
  | { readonly kind: "text_delta"; readonly text: string }
  | { readonly kind: "completed"; readonly usage: TokenUsage | null }
  | { readonly kind: "failed"; readonly message: string };

export class ProviderStreamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ProviderStreamError";
  }
}

/** The sentinel `/v1/chat/completions` ends with. Harmless here, and never a payload. */
const DONE_SENTINEL = "[DONE]";

/** How much of an unparseable payload goes into the message. Gateway framing, not a key. */
const SNIPPET_LENGTH = 80;

const EVENT = {
  created: "response.created",
  reasoningDelta: "response.reasoning_summary_text.delta",
  textDelta: "response.output_text.delta",
  completed: "response.completed",
  failed: "response.failed",
  incomplete: "response.incomplete",
  error: "error",
} as const;

const createdSchema = z.object({ response: z.object({ id: z.string().min(1) }) });

const deltaSchema = z.object({ delta: z.string() });

// snake_case on the wire, mapped here and nowhere else.
const usageSchema = z.object({
  input_tokens: z.number().int().nonnegative(),
  output_tokens: z.number().int().nonnegative(),
  total_tokens: z.number().int().nonnegative(),
});

const completedSchema = z.object({
  response: z.object({ usage: usageSchema.nullish() }),
});

// Lenient on purpose: a malformed failure notice must still reach the user as a
// failure, not as a second, different error about the shape of the first one.
const failedSchema = z.looseObject({
  response: z.looseObject({ error: z.looseObject({ message: z.string().optional() }).nullish() }).nullish(),
});

const errorSchema = z.looseObject({
  message: z.string().optional(),
  code: z.string().nullish(),
});

const incompleteSchema = z.looseObject({
  response: z
    .looseObject({ incomplete_details: z.looseObject({ reason: z.string().optional() }).nullish() })
    .nullish(),
});

function parsePayload(event: SseEvent): unknown {
  try {
    return JSON.parse(event.data) as unknown;
  } catch {
    const snippet = event.data.slice(0, SNIPPET_LENGTH);
    throw new ProviderStreamError(`${event.name}: payload is not JSON: ${snippet}`);
  }
}

function read<Schema extends z.ZodType>(
  schema: Schema,
  event: SseEvent,
  payload: unknown,
): z.output<Schema> {
  const parsed = schema.safeParse(payload);
  if (!parsed.success) {
    throw new ProviderStreamError(`${event.name}: ${z.prettifyError(parsed.error)}`);
  }
  return parsed.data;
}

function toUsage(usage: z.output<typeof usageSchema> | null | undefined): TokenUsage | null {
  if (!usage) return null;
  return {
    inputTokens: usage.input_tokens,
    outputTokens: usage.output_tokens,
    totalTokens: usage.total_tokens,
  };
}

/** Maps one wire event, or returns nothing when there is nothing worth reporting. */
function mapEvent(event: SseEvent): TurnEvent | undefined {
  if (event.data === DONE_SENTINEL) return undefined;

  switch (event.name) {
    case EVENT.created: {
      const payload = read(createdSchema, event, parsePayload(event));
      return { kind: "started", responseId: payload.response.id };
    }
    case EVENT.reasoningDelta:
    case EVENT.textDelta: {
      const { delta } = read(deltaSchema, event, parsePayload(event));
      // Every event crosses IPC and repaints the panel; an empty one buys nothing.
      if (delta === "") return undefined;
      const kind = event.name === EVENT.textDelta ? "text_delta" : "reasoning_delta";
      return { kind, text: delta };
    }
    case EVENT.completed: {
      const payload = read(completedSchema, event, parsePayload(event));
      return { kind: "completed", usage: toUsage(payload.response.usage) };
    }
    case EVENT.failed: {
      const payload = read(failedSchema, event, parsePayload(event));
      return {
        kind: "failed",
        message: payload.response?.error?.message ?? "the gateway did not say why",
      };
    }
    case EVENT.incomplete: {
      const payload = read(incompleteSchema, event, parsePayload(event));
      const reason = payload.response?.incomplete_details?.reason ?? "no reason given";
      return { kind: "failed", message: `the answer stopped early: ${reason}` };
    }
    case EVENT.error: {
      const payload = read(errorSchema, event, parsePayload(event));
      return {
        kind: "failed",
        message: payload.message ?? payload.code ?? "the gateway reported an error with no message",
      };
    }
    default:
      // Unknown by design. See the note at the top of this file.
      return undefined;
  }
}

export async function* iterateTurnEvents(
  events: AsyncIterable<SseEvent>,
): AsyncGenerator<TurnEvent> {
  for await (const event of events) {
    const mapped = mapEvent(event);
    if (!mapped) continue;

    yield mapped;
    if (mapped.kind === "completed" || mapped.kind === "failed") return;
  }

  // A dropped connection is indistinguishable from a finished answer unless somebody
  // insists on the terminal event. This is that insistence.
  throw new ProviderStreamError("the stream ended before the answer did");
}
