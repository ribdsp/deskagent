import { describe, expect, it } from "vitest";
import { type SseEvent, createSseDecoder, iterateSseStream } from "@/provider/sse";

/** Feeds a body one chunk at a time, which is the only way a socket ever delivers one. */
function decodeAll(chunks: readonly string[]): SseEvent[] {
  const decoder = createSseDecoder();
  const events = chunks.flatMap((chunk) => decoder.push(chunk));
  return [...events, ...decoder.end()];
}

/** A response body, handed over in exactly the pieces a test wants. */
async function* bytes(chunks: readonly Uint8Array[]): AsyncGenerator<Uint8Array> {
  for (const chunk of chunks) yield chunk;
}

describe("createSseDecoder", () => {
  it("reads a named event with its data", () => {
    expect(decodeAll(['event: response.created\ndata: {"id":"resp_1"}\n\n'])).toEqual([
      { name: "response.created", data: '{"id":"resp_1"}' },
    ]);
  });

  it("calls an unnamed event message, as the protocol says", () => {
    expect(decodeAll(["data: hello\n\n"])).toEqual([{ name: "message", data: "hello" }]);
  });

  it("keeps an event together when the socket splits it mid-word", () => {
    // The whole reason this is a decoder and not a `split("\n\n")`: a delta arrives in
    // whatever pieces the network felt like, and half a JSON object is not parseable.
    const events = decodeAll([
      'event: response.output_text.delta\ndata: {"delta":"Mi',
      'xx',
      'x"}\n\n',
    ]);

    expect(events).toEqual([
      { name: "response.output_text.delta", data: '{"delta":"Mixxx"}' },
    ]);
  });

  it("says nothing until the blank line arrives", () => {
    const decoder = createSseDecoder();

    expect(decoder.push("event: response.created\ndata: {}\n")).toEqual([]);
    expect(decoder.push("\n")).toEqual([{ name: "response.created", data: "{}" }]);
  });

  it("reads several events out of one chunk", () => {
    const events = decodeAll(["data: one\n\ndata: two\n\ndata: three\n\n"]);

    expect(events.map((event) => event.data)).toEqual(["one", "two", "three"]);
  });

  it("joins repeated data lines with newlines, because that is one field", () => {
    expect(decodeAll(["data: first\ndata: second\n\n"])[0]?.data).toBe("first\nsecond");
  });

  it("strips exactly one space after the colon", () => {
    expect(decodeAll(["data:  padded\n\n"])[0]?.data).toBe(" padded");
  });

  it("accepts a field with no space at all", () => {
    expect(decodeAll(["event:ping\ndata:{}\n\n"])[0]?.name).toBe("ping");
  });

  it("accepts a field name with no value", () => {
    expect(decodeAll(["data\n\n"])).toEqual([{ name: "message", data: "" }]);
  });

  it("ignores a comment, which is how a gateway keeps a quiet connection warm", () => {
    // A keepalive must not surface as an event with nothing in it; the layer above
    // would have to special-case it, and one day would forget to.
    expect(decodeAll([": keepalive\n\n", "data: real\n\n"])).toEqual([
      { name: "message", data: "real" },
    ]);
  });

  it.each([
    ["CRLF", "event: a\r\ndata: 1\r\n\r\n"],
    ["a lone CR", "event: a\rdata: 1\r\r"],
    ["LF", "event: a\ndata: 1\n\n"],
  ])("accepts %s line endings", (_label, body) => {
    expect(decodeAll([body])).toEqual([{ name: "a", data: "1" }]);
  });

  it("does not mistake a split CRLF for a blank line", () => {
    // "\r" at the end of a chunk is ambiguous until the next chunk arrives. Guessing
    // wrong here dispatches half an event and then a stray empty one.
    const decoder = createSseDecoder();

    expect(decoder.push("data: 1\r")).toEqual([]);
    expect(decoder.push("\ndata: 2\r\n\r\n")).toEqual([{ name: "message", data: "1\n2" }]);
  });

  it("ignores fields it has no use for", () => {
    // `id` and `retry` exist for reconnection, which this client deliberately does not
    // do. They must not end up mistaken for data.
    expect(decodeAll(["id: 42\nretry: 3000\ndata: kept\n\n"])).toEqual([
      { name: "message", data: "kept" },
    ]);
  });

  it("drops a blank line that terminates nothing", () => {
    expect(decodeAll(["\n\n\ndata: only\n\n"])).toEqual([{ name: "message", data: "only" }]);
  });

  it("forgets an event name once its event has been dispatched", () => {
    // Otherwise a stream that names one event and then sends bare data attributes the
    // rest of the answer to the wrong kind of event.
    expect(decodeAll(["event: named\ndata: 1\n\ndata: 2\n\n"]).map((event) => event.name)).toEqual([
      "named",
      "message",
    ]);
  });

  it("strips a byte-order mark from the front of the stream", () => {
    expect(decodeAll(["﻿data: clean\n\n"])).toEqual([{ name: "message", data: "clean" }]);
  });

  it("hands the payload over untouched, sentinels included", () => {
    // `[DONE]` means something to the layer that reads payloads, and nothing here.
    expect(decodeAll(["data: [DONE]\n\n"])[0]?.data).toBe("[DONE]");
  });

  it("flushes a final event whose blank line never arrived", () => {
    // A departure from the letter of the protocol, which discards an unterminated
    // block. Bodies that end one newline short of the blank line are common enough
    // that obeying it would throw away a finished `response.completed`.
    expect(decodeAll(["event: response.completed\ndata: {}\n"])).toEqual([
      { name: "response.completed", data: "{}" },
    ]);
  });

  it("invents nothing from a trailing fragment that carried no data", () => {
    expect(decodeAll(["event: response.completed"])).toEqual([]);
  });

  it("has nothing to say about an empty body", () => {
    expect(decodeAll([])).toEqual([]);
    expect(decodeAll([""])).toEqual([]);
  });
});

describe("iterateSseStream", () => {
  it("decodes bytes into events", async () => {
    const body = bytes([new TextEncoder().encode('event: a\ndata: {"n":1}\n\n')]);

    const events: SseEvent[] = [];
    for await (const event of iterateSseStream(body)) events.push(event);

    expect(events).toEqual([{ name: "a", data: '{"n":1}' }]);
  });

  it("survives a character split across two chunks", async () => {
    // 🎧 is four bytes. Decoding each chunk on its own turns it into replacement
    // characters, and the model's text arrives visibly corrupted.
    const whole = new TextEncoder().encode("data: 🎧\n\n");
    const split = 8;

    const events: SseEvent[] = [];
    for await (const event of iterateSseStream(bytes([whole.slice(0, split), whole.slice(split)]))) {
      events.push(event);
    }

    expect(events).toEqual([{ name: "message", data: "🎧" }]);
  });

  it("flushes what the body ended with", async () => {
    const body = bytes([new TextEncoder().encode("data: last\n")]);

    const events: SseEvent[] = [];
    for await (const event of iterateSseStream(body)) events.push(event);

    expect(events).toEqual([{ name: "message", data: "last" }]);
  });
});
