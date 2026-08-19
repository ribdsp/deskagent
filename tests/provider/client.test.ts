import { describe, expect, it } from "vitest";
import { ProviderRequestError, streamTurn } from "@/provider/client";
import type { HttpRequest } from "@/provider/responses_request";
import type { TurnEvent } from "@/provider/responses_stream";

const request: HttpRequest = {
  url: "https://gateway.example.com/v1/responses",
  method: "POST",
  headers: { authorization: "Bearer sk-test", "content-type": "application/json" },
  body: '{"model":"deskagent/chat"}',
};

const TURN_BODY = [
  'event: response.created\ndata: {"response":{"id":"resp_1"}}\n\n',
  'event: response.output_text.delta\ndata: {"delta":"Mixxx."}\n\n',
  'event: response.completed\ndata: {"response":{"id":"resp_1"}}\n\n',
];

/** A gateway that answers with the given body, chunk by chunk. */
function respondWith(
  chunks: readonly string[],
  init: ResponseInit = { headers: { "content-type": "text/event-stream" } },
): typeof fetch {
  return () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    });
    return Promise.resolve(new Response(stream, init));
  };
}

/** A gateway that never answers, and only stops when the signal says so -- like the real one. */
const hangs: typeof fetch = (_url, init) =>
  new Promise((_resolve, reject) => {
    const signal = init?.signal;
    if (!signal) return;
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    signal.addEventListener("abort", () => {
      reject(signal.reason);
    });
  });

async function collect(fetchImpl: typeof fetch, timeoutMs = 5_000): Promise<TurnEvent[]> {
  const events: TurnEvent[] = [];
  for await (const event of streamTurn({ request, timeoutMs, fetchImpl })) events.push(event);
  return events;
}

describe("streamTurn", () => {
  it("turns a streamed body into turn events", async () => {
    const events = await collect(respondWith(TURN_BODY));

    expect(events).toEqual([
      { kind: "started", responseId: "resp_1" },
      { kind: "text_delta", text: "Mixxx." },
      { kind: "completed", usage: null },
    ]);
  });

  it("sends the request exactly as it was built", async () => {
    const seen: Array<{ url: string; init: RequestInit | undefined }> = [];
    const fetchImpl: typeof fetch = (url, init) => {
      seen.push({ url: String(url), init });
      return respondWith(TURN_BODY)(url, init);
    };

    await collect(fetchImpl);

    expect(seen).toHaveLength(1);
    expect(seen[0]?.url).toBe(request.url);
    expect(seen[0]?.init).toMatchObject({
      method: "POST",
      headers: request.headers,
      body: request.body,
    });
    // Without a signal the request outlives the app's patience for it.
    expect(seen[0]?.init?.signal).toBeInstanceOf(AbortSignal);
  });

  it("reports what the gateway said when it refuses", async () => {
    // "Request failed" is the message that makes a wrong key indistinguishable from a
    // wrong model name. The status and the gateway's own words go in.
    const fetchImpl: typeof fetch = () =>
      Promise.resolve(
        new Response('{"error":{"message":"invalid api key"}}', {
          status: 401,
          statusText: "Unauthorized",
          headers: { "content-type": "application/json" },
        }),
      );

    await expect(collect(fetchImpl)).rejects.toThrow(/401.*invalid api key/s);
  });

  it("says so when the gateway answers with something other than a stream", async () => {
    // A gateway that ignores `stream: true` returns one JSON object with a 200. Read as
    // a stream that would look like an answer that never arrived.
    const fetchImpl: typeof fetch = () =>
      Promise.resolve(
        new Response('{"id":"resp_1","output":[]}', {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      );

    await expect(collect(fetchImpl)).rejects.toThrow(/application\/json/);
  });

  it("says so when a 200 arrives with no body at all", async () => {
    const fetchImpl: typeof fetch = () =>
      Promise.resolve(
        new Response(null, { status: 204, headers: { "content-type": "text/event-stream" } }),
      );

    await expect(collect(fetchImpl)).rejects.toThrow(ProviderRequestError);
  });

  it("names the gateway it could not reach", async () => {
    // What an unplugged network looks like: `TypeError: fetch failed`, which says
    // nothing about which host or why the app is suddenly useless.
    const fetchImpl: typeof fetch = () => Promise.reject(new TypeError("fetch failed"));

    await expect(collect(fetchImpl)).rejects.toThrow(/gateway\.example\.com/);
  });

  it("keeps the underlying failure as the cause", async () => {
    const underlying = new TypeError("fetch failed");
    const fetchImpl: typeof fetch = () => Promise.reject(underlying);

    await expect(collect(fetchImpl)).rejects.toMatchObject({ cause: underlying });
  });

  it("gives up on a gateway that never answers, and says how long it waited", async () => {
    // A hung connection with no timeout is a panel that spins until the app is killed.
    await expect(collect(hangs, 5)).rejects.toThrow(/5 ms/);
  });

  it("lets a cancelled turn read as cancelled, not as a failure", async () => {
    // Pressing stop is not an error to report; the turn service has to be able to tell
    // the difference.
    const controller = new AbortController();
    controller.abort();

    const run = async (): Promise<void> => {
      for await (const _event of streamTurn({
        request,
        timeoutMs: 5_000,
        fetchImpl: hangs,
        signal: controller.signal,
      })) {
        // nothing: the stream never starts
      }
    };

    await expect(run()).rejects.toMatchObject({ name: "AbortError" });
  });

  it("lets a broken stream stay broken rather than blaming the network", async () => {
    // The body arrived; it just stopped mid-answer. Reporting that as "cannot reach the
    // gateway" would send someone to check their wifi.
    const fetchImpl = respondWith([
      'event: response.created\ndata: {"response":{"id":"resp_1"}}\n\n',
      'event: response.output_text.delta\ndata: {"delta":"half a sen"}\n\n',
    ]);

    await expect(collect(fetchImpl)).rejects.toThrow(/ended before/);
  });
});
