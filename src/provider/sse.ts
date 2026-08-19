/**
 * Server-sent events, decoded incrementally.
 *
 * A gateway streams a turn as `text/event-stream`, and the socket delivers it in
 * whatever pieces it likes: half a line, three events at once, a keepalive comment
 * in the middle. This module does one job -- turn bytes into framed events -- and
 * knows nothing about what a payload means. `responses_stream.ts` reads the payloads.
 *
 * Written against the WHATWG event-stream rules, with one deliberate departure noted
 * at `end()`.
 */

export interface SseEvent {
  /** The `event:` field, or "message" when the stream did not name one. */
  readonly name: string;
  /** Every `data:` line of this event, joined with newlines. Not parsed here. */
  readonly data: string;
}

/** The protocol's default event type, used when a block carries no `event:` field. */
const DEFAULT_EVENT_NAME = "message";

const BYTE_ORDER_MARK = "﻿";

/** `\r\n`, `\n` and a lone `\r` all end a line, and gateways use all three. */
const LINE_TERMINATOR = /\r\n|\r|\n/g;

export interface SseDecoder {
  /** Consumes a piece of the body and returns the events it completed, if any. */
  push(text: string): SseEvent[];
  /** Consumes whatever the body ended with. Call once, after the last `push`. */
  end(): SseEvent[];
}

export function createSseDecoder(): SseDecoder {
  /** Text received but not yet known to be a whole line. */
  let pending = "";
  let atStreamStart = true;
  let name = DEFAULT_EVENT_NAME;
  let dataLines: string[] = [];

  /**
   * Ends the current block. Returns nothing when no `data:` field was seen, so a
   * keepalive or a stray blank line cannot surface as an empty event -- the layer
   * above would have to special-case it, and one day would forget to.
   */
  function dispatch(): SseEvent | undefined {
    const carriedData = dataLines.length > 0;
    const event = carriedData ? { name, data: dataLines.join("\n") } : undefined;
    // Reset either way: an event name belongs to the block it appeared in.
    name = DEFAULT_EVENT_NAME;
    dataLines = [];
    return event;
  }

  function handleLine(line: string): SseEvent | undefined {
    if (line === "") return dispatch();
    // A line starting with a colon is a comment. Gateways send them to keep an idle
    // connection from being closed by something in the middle.
    if (line.startsWith(":")) return undefined;

    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    const rawValue = colon === -1 ? "" : line.slice(colon + 1);
    const value = rawValue.startsWith(" ") ? rawValue.slice(1) : rawValue;

    if (field === "event") name = value;
    else if (field === "data") dataLines.push(value);
    // `id` and `retry` are ignored on purpose: this client never reconnects a stream.
    // Resuming a half-finished answer would repeat text the user has already read.
    return undefined;
  }

  function push(text: string): SseEvent[] {
    let incoming = text;
    if (atStreamStart) {
      // One code unit after decoding, so it can never straddle a chunk boundary.
      if (incoming.startsWith(BYTE_ORDER_MARK)) incoming = incoming.slice(BYTE_ORDER_MARK.length);
      atStreamStart = false;
    }
    pending += incoming;

    const events: SseEvent[] = [];
    let consumed = 0;
    LINE_TERMINATOR.lastIndex = 0;
    let match = LINE_TERMINATOR.exec(pending);
    while (match !== null) {
      // A `\r` at the very end is ambiguous: the `\n` of a `\r\n` may be in the next
      // chunk. Treating it as a line ending now dispatches half an event.
      if (match[0] === "\r" && match.index + 1 === pending.length) break;

      const event = handleLine(pending.slice(consumed, match.index));
      if (event) events.push(event);
      consumed = match.index + match[0].length;
      LINE_TERMINATOR.lastIndex = consumed;
      match = LINE_TERMINATOR.exec(pending);
    }

    pending = pending.slice(consumed);
    return events;
  }

  function end(): SseEvent[] {
    // The protocol discards an unterminated final block. Bodies that stop one newline
    // short of the blank line are common enough that obeying that would throw away a
    // finished `response.completed`, so the remainder is treated as a last line and
    // dispatched if it carried data. A truncated payload then fails as bad JSON one
    // layer up, which is the honest outcome either way.
    const events = pending === "" ? [] : push("\n");
    pending = "";
    const last = dispatch();
    if (last) events.push(last);
    return events;
  }

  return { push, end };
}

/**
 * Frames a response body into events.
 *
 * Takes any async iterable of bytes rather than a `Response`, so a test can hand it
 * three chunks split exactly where they hurt.
 */
export async function* iterateSseStream(
  body: AsyncIterable<Uint8Array>,
): AsyncGenerator<SseEvent> {
  const decoder = createSseDecoder();
  const text = new TextDecoder("utf-8");

  for await (const chunk of body) {
    // `stream: true` is what keeps a multi-byte character split across two chunks from
    // decoding as replacement characters. One emoji in a delta is enough to show it.
    for (const event of decoder.push(text.decode(chunk, { stream: true }))) yield event;
  }

  for (const event of decoder.push(text.decode())) yield event;
  for (const event of decoder.end()) yield event;
}
