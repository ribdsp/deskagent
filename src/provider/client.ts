import { type HttpRequest, ProviderConfigError } from "./responses_request";
import { type TurnEvent, iterateTurnEvents } from "./responses_stream";
import { iterateSseStream } from "./sse";

/**
 * Sends a built request and streams the turn back.
 *
 * The three provider layers meet here: HTTP, then SSE framing, then event meaning.
 * Everything before the first byte of the body is wrapped in an error that names the
 * gateway -- an unplugged network otherwise surfaces as `TypeError: fetch failed`,
 * which tells nobody which host or why the panel has gone quiet. Once the body starts
 * arriving, errors are left alone: a stream that breaks mid-answer is not a network
 * that cannot be reached, and saying so would send someone to check their wifi.
 *
 * `fetch` is injected so the tests exercise this code rather than a mock of it.
 */

/** The gateway could not be reached, or refused. Distinct from a turn it failed. */
export class ProviderRequestError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "ProviderRequestError";
  }
}

export interface StreamTurnOptions {
  readonly request: HttpRequest;
  /** How long to wait for the gateway before giving up. */
  readonly timeoutMs: number;
  /** Cancels the turn. Aborting reads as cancellation, never as a failure. */
  readonly signal?: AbortSignal;
  readonly fetchImpl?: typeof fetch;
}

const EVENT_STREAM = "text/event-stream";

/** How much of a refusal goes into the message. The gateway's words, not a credential. */
const SNIPPET_LENGTH = 300;

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function isTimeoutError(error: unknown): boolean {
  return error instanceof Error && error.name === "TimeoutError";
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Reads a response body as chunks.
 *
 * Written against the reader rather than async iteration, which is not part of the
 * `ReadableStream` type everywhere this bundle is compiled for.
 */
async function* readChunks(body: ReadableStream<Uint8Array>): AsyncGenerator<Uint8Array> {
  const reader = body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      if (value && value.byteLength > 0) yield value;
    }
  } finally {
    // Frees the socket when the consumer walks away mid-stream -- a stop button, or a
    // mapping error. Cancelling a finished stream does nothing.
    await reader.cancel().catch((error: unknown) => {
      console.error("[provider] could not release the response body", error);
    });
  }
}

export async function* streamTurn(options: StreamTurnOptions): AsyncGenerator<TurnEvent> {
  const { request, timeoutMs, signal, fetchImpl = fetch } = options;
  const origin = new URL(request.url).origin;

  const deadline = AbortSignal.timeout(timeoutMs);
  const combined = signal ? AbortSignal.any([deadline, signal]) : deadline;

  let response: Response;
  try {
    response = await fetchImpl(request.url, {
      method: request.method,
      headers: request.headers,
      body: request.body,
      signal: combined,
    });
  } catch (error: unknown) {
    // Cancellation is a decision, not a fault. It travels untouched so the turn
    // service can tell the two apart.
    if (isAbortError(error)) throw error;
    if (isTimeoutError(error)) {
      throw new ProviderRequestError(
        `the gateway at ${origin} did not answer within ${timeoutMs} ms`,
        { cause: error },
      );
    }
    throw new ProviderRequestError(`cannot reach the gateway at ${origin}: ${describe(error)}`, {
      cause: error,
    });
  }

  if (!response.ok) {
    const detail = (await response.text().catch(() => "")).slice(0, SNIPPET_LENGTH);
    throw new ProviderRequestError(
      `the gateway at ${origin} refused the request: ${response.status} ${response.statusText}\n${detail}`.trim(),
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes(EVENT_STREAM)) {
    // A gateway that ignores `stream: true` answers with one JSON object and a 200.
    // Read as a stream that is an answer which never arrives.
    const detail = (await response.text().catch(() => "")).slice(0, SNIPPET_LENGTH);
    throw new ProviderRequestError(
      `the gateway at ${origin} answered with ${contentType || "no content type"} instead of ${EVENT_STREAM}\n${detail}`.trim(),
    );
  }

  if (!response.body) {
    throw new ProviderRequestError(`the gateway at ${origin} answered ${response.status} with no body`);
  }

  yield* iterateTurnEvents(iterateSseStream(readChunks(response.body)));
}

// Re-exported so a caller needs one import to handle everything this path can raise.
export { ProviderConfigError };
