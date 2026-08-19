import { describe, expect, it } from "vitest";
import type { SseEvent } from "@/provider/sse";
import {
  ProviderStreamError,
  type TurnEvent,
  iterateTurnEvents,
} from "@/provider/responses_stream";

/** An SSE event, as the framing layer would hand it over. */
function sse(name: string, payload: unknown): SseEvent {
  return { name, data: typeof payload === "string" ? payload : JSON.stringify(payload) };
}

async function* streamOf(events: readonly SseEvent[]): AsyncGenerator<SseEvent> {
  for (const event of events) yield event;
}

async function collect(events: readonly SseEvent[]): Promise<TurnEvent[]> {
  const collected: TurnEvent[] = [];
  for await (const event of iterateTurnEvents(streamOf(events))) collected.push(event);
  return collected;
}

const CREATED = sse("response.created", { response: { id: "resp_1" } });
const COMPLETED = sse("response.completed", { response: { id: "resp_1" } });

describe("iterateTurnEvents", () => {
  it("maps the sequence a real turn produces", async () => {
    // Exactly the order measured against the gateway: created, a reasoning summary,
    // then the answer itself.
    const events = await collect([
      CREATED,
      sse("response.reasoning_summary_text.delta", { delta: "The title says Mixxx." }),
      sse("response.output_text.delta", { delta: "You have " }),
      sse("response.output_text.delta", { delta: "Mixxx open." }),
      COMPLETED,
    ]);

    expect(events).toEqual([
      { kind: "started", responseId: "resp_1" },
      { kind: "reasoning_delta", text: "The title says Mixxx." },
      { kind: "text_delta", text: "You have " },
      { kind: "text_delta", text: "Mixxx open." },
      { kind: "completed", usage: null },
    ]);
  });

  it("reads the token usage the gateway reports", async () => {
    const events = await collect([
      CREATED,
      sse("response.completed", {
        response: {
          id: "resp_1",
          usage: { input_tokens: 9588, output_tokens: 412, total_tokens: 10_000 },
        },
      }),
    ]);

    // snake_case on the wire, camelCase everywhere inside this app.
    expect(events.at(-1)).toEqual({
      kind: "completed",
      usage: { inputTokens: 9588, outputTokens: 412, totalTokens: 10_000 },
    });
  });

  it("ignores an event it has never heard of", async () => {
    // Gateways add events. Treating an unknown one as a failure would break the app on
    // somebody else's upgrade.
    const events = await collect([
      CREATED,
      sse("response.output_item.added", { item: { type: "message" } }),
      sse("response.in_progress", {}),
      COMPLETED,
    ]);

    expect(events.map((event) => event.kind)).toEqual(["started", "completed"]);
  });

  it("ignores the [DONE] sentinel that other endpoints send", async () => {
    const events = await collect([CREATED, COMPLETED, { name: "message", data: "[DONE]" }]);

    expect(events.map((event) => event.kind)).toEqual(["started", "completed"]);
  });

  it("says nothing about an empty delta", async () => {
    // Harmless on the wire, but every event crosses IPC and repaints the panel.
    const events = await collect([
      CREATED,
      sse("response.output_text.delta", { delta: "" }),
      COMPLETED,
    ]);

    expect(events.map((event) => event.kind)).toEqual(["started", "completed"]);
  });

  it("reports a response the gateway itself failed", async () => {
    // Not an exception: the transport worked, and the model has a reason the user
    // should see.
    const events = await collect([
      CREATED,
      sse("response.failed", {
        response: { id: "resp_1", error: { code: "server_error", message: "upstream refused" } },
      }),
    ]);

    expect(events.at(-1)).toEqual({ kind: "failed", message: "upstream refused" });
  });

  it("reports a bare error event", async () => {
    const events = await collect([
      CREATED,
      sse("error", { type: "error", code: "rate_limit", message: "slow down" }),
    ]);

    expect(events.at(-1)).toEqual({ kind: "failed", message: "slow down" });
  });

  it("reports an answer the gateway cut short, with the reason it gave", async () => {
    const events = await collect([
      CREATED,
      sse("response.incomplete", {
        response: { id: "resp_1", incomplete_details: { reason: "max_output_tokens" } },
      }),
    ]);

    expect(events.at(-1)).toEqual({
      kind: "failed",
      message: "the answer stopped early: max_output_tokens",
    });
  });

  it("stops reading once the turn has failed", async () => {
    const events = await collect([
      CREATED,
      sse("response.failed", { response: { error: { message: "gone" } } }),
      sse("response.output_text.delta", { delta: "text after the end" }),
    ]);

    expect(events.map((event) => event.kind)).toEqual(["started", "failed"]);
  });

  it("names the event whose payload is not JSON", async () => {
    // "Unexpected token in JSON at position 4" with no other context is a bug report
    // nobody can act on.
    await expect(collect([CREATED, { name: "response.output_text.delta", data: "{not json" }]))
      .rejects.toThrow(/response\.output_text\.delta/);
  });

  it("refuses a delta with no text in it", async () => {
    // A malformed event from a gateway that speaks nearly the right protocol is worth
    // a loud failure; silently dropping it loses part of the answer.
    await expect(collect([CREATED, sse("response.output_text.delta", { text: "wrong field" })]))
      .rejects.toThrow(ProviderStreamError);
  });

  it("refuses a created event with no response id", async () => {
    await expect(collect([sse("response.created", {})])).rejects.toThrow(ProviderStreamError);
  });

  it("complains when the stream ends before the answer does", async () => {
    // The failure this exists for: a dropped connection looks exactly like a finished
    // answer unless somebody checks for the terminal event.
    await expect(
      collect([CREATED, sse("response.output_text.delta", { delta: "half a sen" })]),
    ).rejects.toThrow(/ended/i);
  });

  it("is content when the stream ends right after completion", async () => {
    await expect(collect([CREATED, COMPLETED])).resolves.toHaveLength(2);
  });

  it("is content when the stream ends right after a failure", async () => {
    const events = await collect([
      CREATED,
      sse("response.failed", { response: { error: { message: "no" } } }),
    ]);

    expect(events).toHaveLength(2);
  });

  it("complains about a stream with nothing in it at all", async () => {
    await expect(collect([])).rejects.toThrow(ProviderStreamError);
  });
});
