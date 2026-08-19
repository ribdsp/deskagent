import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type ConversationStore, createConversationStore } from "@/conversation/store";
import {
  type ChatUpdate,
  EmptyTurnError,
  type TurnService,
  TurnBusyError,
  createTurnService,
} from "@/conversation/turn";
import { IN_MEMORY, type OpenedDatabase, openDatabase } from "@/db/open";
import { ProviderRequestError } from "@/provider/client";
import type { TurnMessage } from "@/provider/responses_request";
import type { TurnEvent } from "@/provider/responses_stream";

let database: OpenedDatabase;
let store: ConversationStore;
/** Every transcript the fake provider was asked to answer, newest last. */
let sent: TurnMessage[][];
let updates: ChatUpdate[];

beforeEach(() => {
  database = openDatabase(IN_MEMORY);
  let counter = 0;
  store = createConversationStore({ db: database.db, newId: () => `id-${++counter}` });
  sent = [];
  updates = [];
});

afterEach(() => {
  database.close();
});

const CREATED: TurnEvent = { kind: "started", responseId: "resp_1" };
const COMPLETED: TurnEvent = { kind: "completed", usage: null };

/** A provider that answers with a fixed script and records what it was asked. */
function scripted(...events: readonly TurnEvent[]) {
  return (messages: readonly TurnMessage[]): AsyncIterable<TurnEvent> => {
    sent.push([...messages]);
    return (async function* stream() {
      for (const event of events) yield event;
    })();
  };
}

/** A provider that answers, then waits to be cancelled. */
function scriptedThenHangs(...events: readonly TurnEvent[]) {
  return (
    messages: readonly TurnMessage[],
    signal: AbortSignal,
  ): AsyncIterable<TurnEvent> => {
    sent.push([...messages]);
    return (async function* stream() {
      for (const event of events) yield event;
      await new Promise<void>((resolve) => {
        signal.addEventListener("abort", () => resolve());
      });
      throw new DOMException("cancelled", "AbortError");
    })();
  };
}

function serviceWith(sendTurn: Parameters<typeof createTurnService>[0]["sendTurn"]): TurnService {
  const service = createTurnService({ store, sendTurn });
  service.subscribe((update) => updates.push(update));
  return service;
}

/** Waits for the service to go quiet, which is the only signal a detached turn gives. */
async function untilIdle(service: TurnService): Promise<void> {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    if (service.snapshot().status === "idle") return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error("the turn never finished");
}

function partsOf(conversationId: string, ordinal: number) {
  const message = store.loadConversation(conversationId)?.messages[ordinal];
  return message?.parts.map((part) => ({ kind: part.kind, text: part.text })) ?? [];
}

describe("send", () => {
  it("records the question and then the answer", async () => {
    const service = serviceWith(
      scripted(
        CREATED,
        { kind: "reasoning_delta", text: "the title says Mixxx" },
        { kind: "text_delta", text: "You have " },
        { kind: "text_delta", text: "Mixxx open." },
        COMPLETED,
      ),
    );

    const conversationId = await service.send({ text: "what am I looking at?" });
    await untilIdle(service);

    expect(partsOf(conversationId, 0)).toEqual([
      { kind: "text", text: "what am I looking at?" },
    ]);
    // Reasoning is kept beside the answer, not folded into it: the panel shows it in a
    // separate trace the user can collapse.
    expect(partsOf(conversationId, 1)).toEqual([
      { kind: "reasoning", text: "the title says Mixxx" },
      { kind: "text", text: "You have Mixxx open." },
    ]);
  });

  it("starts a conversation, titled from the question", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "hi" }, COMPLETED));

    const conversationId = await service.send({ text: "  how do I beatmatch in Mixxx?  " });

    expect(store.loadConversation(conversationId)?.conversation.title).toBe(
      "how do I beatmatch in Mixxx?",
    );
    await untilIdle(service);
  });

  it("keeps talking in the conversation it was given", async () => {
    const existing = store.createConversation({ title: "kept" });
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "ok" }, COMPLETED));

    const conversationId = await service.send({ conversationId: existing.id, text: "again" });
    await untilIdle(service);

    expect(conversationId).toBe(existing.id);
    expect(store.listConversations()).toHaveLength(1);
  });

  it("tells the panel what is happening, in order", async () => {
    const service = serviceWith(
      scripted(
        CREATED,
        { kind: "reasoning_delta", text: "thinking" },
        { kind: "text_delta", text: "answer" },
        COMPLETED,
      ),
    );

    await service.send({ text: "go" });
    await untilIdle(service);

    expect(updates.map((update) => update.kind)).toEqual([
      "user_message",
      "turn_started",
      "reasoning_delta",
      "text_delta",
      "turn_finished",
    ]);
  });

  it("returns before the answer does, and finishes it with nobody listening", async () => {
    // The design commitment, in one test: the panel can be hidden -- or reloaded, which
    // takes every listener with it -- and the turn still lands in the history.
    const service = createTurnService({
      store,
      sendTurn: scripted(CREATED, { kind: "text_delta", text: "finished anyway" }, COMPLETED),
    });
    const unsubscribe = service.subscribe((update) => updates.push(update));

    const conversationId = await service.send({ text: "long question" });
    expect(service.snapshot().status).toBe("streaming");
    unsubscribe();

    await untilIdle(service);
    expect(partsOf(conversationId, 1)).toEqual([{ kind: "text", text: "finished anyway" }]);
    // Only the two updates that belong to starting the turn; every delta and the
    // finish arrived after the last listener was gone.
    expect(updates.map((update) => update.kind)).toEqual(["user_message", "turn_started"]);
  });

  it("keeps the part of an answer that arrived before the gateway gave up", async () => {
    const service = serviceWith(
      scripted(
        CREATED,
        { kind: "text_delta", text: "You have Mi" },
        { kind: "failed", message: "upstream refused" },
      ),
    );

    const conversationId = await service.send({ text: "go" });
    await untilIdle(service);

    // Throwing the partial text away would erase something the user watched appear.
    expect(partsOf(conversationId, 1)).toEqual([
      { kind: "text", text: "You have Mi" },
      { kind: "error", text: "upstream refused" },
    ]);
  });

  it("writes a failure the transcript can still show tomorrow", async () => {
    const service = serviceWith(() => {
      throw new ProviderRequestError("cannot reach the gateway at https://gateway.example.com");
    });

    const conversationId = await service.send({ text: "go" });
    await untilIdle(service);

    expect(partsOf(conversationId, 1)).toEqual([
      { kind: "error", text: "cannot reach the gateway at https://gateway.example.com" },
    ]);
    const finished = updates.at(-1);
    expect(finished).toMatchObject({ kind: "turn_finished" });
  });

  it("says so when the model answered with nothing at all", async () => {
    // An empty assistant bubble is indistinguishable from a bug in the panel.
    const service = serviceWith(scripted(CREATED, COMPLETED));

    const conversationId = await service.send({ text: "go" });
    await untilIdle(service);

    expect(partsOf(conversationId, 1)).toEqual([
      { kind: "error", text: "the model returned an empty answer" },
    ]);
  });

  it("refuses a second turn while one is still streaming", async () => {
    const service = serviceWith(scriptedThenHangs(CREATED, { kind: "text_delta", text: "a" }));

    await service.send({ text: "first" });

    await expect(service.send({ text: "second" })).rejects.toThrow(TurnBusyError);
    service.cancel();
    await untilIdle(service);
  });

  it("refuses a question with nothing in it", async () => {
    const service = serviceWith(scripted(CREATED, COMPLETED));

    await expect(service.send({ text: "   " })).rejects.toThrow(EmptyTurnError);
    expect(store.listConversations()).toHaveLength(0);
  });

  it("accepts an image with no words, because a screenshot is a question too", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "red" }, COMPLETED));

    const conversationId = await service.send({
      text: "",
      images: ["data:image/png;base64,iVBORw0KGgo="],
    });
    await untilIdle(service);

    expect(partsOf(conversationId, 0).map((part) => part.kind)).toEqual(["image"]);
    expect(sent[0]?.[0]?.content).toEqual([
      { kind: "image", dataUrl: "data:image/png;base64,iVBORw0KGgo=" },
    ]);
  });

  it("replays the conversation without handing the model its own reasoning back", async () => {
    // Reasoning summaries are for the person reading, not context to be re-sent -- and
    // an error part is not something the model ever said.
    const first = serviceWith(
      scripted(
        CREATED,
        { kind: "reasoning_delta", text: "private" },
        { kind: "text_delta", text: "Mixxx." },
        COMPLETED,
      ),
    );
    const conversationId = await first.send({ text: "what is this?" });
    await untilIdle(first);

    const second = serviceWith(scripted(CREATED, { kind: "text_delta", text: "ok" }, COMPLETED));
    await second.send({ conversationId, text: "and now?" });
    await untilIdle(second);

    expect(sent[1]).toEqual([
      { role: "user", content: [{ kind: "text", text: "what is this?" }] },
      { role: "assistant", content: [{ kind: "text", text: "Mixxx." }] },
      { role: "user", content: [{ kind: "text", text: "and now?" }] },
    ]);
  });

  it("does not replay a turn that only ever produced an error", async () => {
    // A message with no content at all is rejected by the request builder, which would
    // make one failed turn poison every turn after it.
    const failing = serviceWith(() => {
      throw new ProviderRequestError("offline");
    });
    const conversationId = await failing.send({ text: "first" });
    await untilIdle(failing);

    const recovered = serviceWith(scripted(CREATED, { kind: "text_delta", text: "ok" }, COMPLETED));
    await recovered.send({ conversationId, text: "second" });
    await untilIdle(recovered);

    expect(sent.at(-1)).toEqual([
      { role: "user", content: [{ kind: "text", text: "first" }] },
      { role: "user", content: [{ kind: "text", text: "second" }] },
    ]);
  });
});

describe("cancel", () => {
  it("keeps what had arrived, and does not call stopping an error", async () => {
    const service = serviceWith(
      scriptedThenHangs(CREATED, { kind: "text_delta", text: "half an answer" }),
    );

    const conversationId = await service.send({ text: "go" });
    // Wait for the delta to land, so there is something worth keeping.
    for (let attempt = 0; attempt < 100 && service.snapshot().text === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    service.cancel();
    await untilIdle(service);

    expect(partsOf(conversationId, 1)).toEqual([{ kind: "text", text: "half an answer" }]);
    expect(updates.at(-1)).toMatchObject({ kind: "turn_finished", error: null });
  });

  it("does nothing when there is nothing to stop", () => {
    const service = serviceWith(scripted(CREATED, COMPLETED));

    expect(() => service.cancel()).not.toThrow();
  });
});

describe("snapshot", () => {
  it("lets a panel that was closed mid-answer catch up", async () => {
    const service = serviceWith(
      scriptedThenHangs(CREATED, { kind: "reasoning_delta", text: "why" }, {
        kind: "text_delta",
        text: "so far",
      }),
    );

    const conversationId = await service.send({ text: "long question" });
    for (let attempt = 0; attempt < 100 && service.snapshot().text === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }

    // Everything the panel needs to repaint itself from nothing.
    expect(service.snapshot()).toMatchObject({
      status: "streaming",
      reasoning: "why",
      text: "so far",
    });
    expect(service.snapshot().conversation?.id).toBe(conversationId);
    expect(service.snapshot().messages).toHaveLength(1);

    service.cancel();
    await untilIdle(service);
  });

  it("has nothing to show before the first question", () => {
    const service = serviceWith(scripted(CREATED, COMPLETED));

    expect(service.snapshot()).toEqual({
      conversation: null,
      messages: [],
      status: "idle",
      streamingConversationId: null,
      reasoning: "",
      text: "",
    });
  });

  it("keeps the live tail out of a conversation it does not belong to", async () => {
    // `reasoning` and `text` mean "the tail of what you are looking at". Leaving them
    // filled while the view is elsewhere is how a half-finished answer gets drawn under
    // the wrong question.
    const service = serviceWith(scriptedThenHangs(CREATED, { kind: "text_delta", text: "here" }));

    const answering = await service.send({ text: "first" });
    for (let attempt = 0; attempt < 100 && service.snapshot().text === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    const other = store.createConversation({ title: "elsewhere" });

    const viewed = service.open(other.id);

    expect(viewed).toMatchObject({ text: "", reasoning: "" });
    // Still says a turn is running, and where -- just not what it has said so far.
    expect(viewed).toMatchObject({ status: "streaming", streamingConversationId: answering });

    service.cancel();
    await untilIdle(service);
  });

  it("forgets the last answer's deltas once it is stored", async () => {
    // Leftover buffers would render the answer twice: once from the transcript, once
    // from the stream that produced it.
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "done" }, COMPLETED));

    await service.send({ text: "go" });
    await untilIdle(service);

    expect(service.snapshot()).toMatchObject({ status: "idle", reasoning: "", text: "" });
    expect(service.snapshot().messages).toHaveLength(2);
  });
});

describe("open", () => {
  it("shows the conversation asked for, with its transcript", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    const first = await service.send({ text: "first question" });
    await untilIdle(service);
    const second = await service.send({ text: "second question" });
    await untilIdle(service);

    const reopened = service.open(first);

    expect(reopened.conversation?.id).toBe(first);
    expect(reopened.messages).toHaveLength(2);
    // And the service remembers, so the next repaint agrees with this one.
    expect(service.snapshot().conversation?.id).toBe(first);
    expect(second).not.toBe(first);
  });

  it("clears the view for a new conversation", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    await service.send({ text: "old question" });
    await untilIdle(service);

    const blank = service.open(null);

    expect(blank.conversation).toBeNull();
    expect(blank.messages).toEqual([]);
  });

  it("refuses a conversation that is not there", () => {
    // Only reachable as a bug or a race with delete. A blank panel would hide both.
    const service = serviceWith(scripted(CREATED, COMPLETED));

    expect(() => service.open("id-missing")).toThrow(/id-missing/);
  });

  it("does not touch a turn that is already running", async () => {
    const service = serviceWith(scriptedThenHangs(CREATED, { kind: "text_delta", text: "mid" }));
    const answering = await service.send({ text: "question" });
    for (let attempt = 0; attempt < 100 && service.snapshot().text === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }

    service.open(null);
    service.cancel();
    await untilIdle(service);

    // Looking away did not lose the answer: it is in the transcript of its own
    // conversation, not of whatever was on screen when it ended.
    expect(partsOf(answering, 1)).toEqual([{ kind: "text", text: "mid" }]);
  });
});

describe("list", () => {
  it("gives the newest conversation first", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    const first = await service.send({ text: "older" });
    await untilIdle(service);
    const second = await service.send({ text: "newer" });
    await untilIdle(service);

    expect(service.list().map((row) => row.id)).toEqual([second, first]);
  });

  it("honours a limit, because the sidebar is not the whole history", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    await service.send({ text: "one" });
    await untilIdle(service);
    await service.send({ text: "two" });
    await untilIdle(service);

    expect(service.list({ limit: 1 })).toHaveLength(1);
  });
});

describe("rename", () => {
  it("changes the title the sidebar shows", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    const conversationId = await service.send({ text: "auto-titled from this" });
    await untilIdle(service);

    expect(service.rename(conversationId, "  Mixxx setup  ")).toBe(true);
    expect(service.list()[0]?.title).toBe("Mixxx setup");
  });

  it("says when there was nothing to rename", () => {
    const service = serviceWith(scripted(CREATED, COMPLETED));

    expect(service.rename("id-missing", "anything")).toBe(false);
  });
});

describe("remove", () => {
  it("deletes the conversation and everything said in it", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    const conversationId = await service.send({ text: "throwaway" });
    await untilIdle(service);

    expect(service.remove(conversationId)).toBe(true);
    expect(service.list()).toEqual([]);
  });

  it("empties the view when the deleted conversation was the one on screen", async () => {
    const service = serviceWith(scripted(CREATED, { kind: "text_delta", text: "a" }, COMPLETED));
    const conversationId = await service.send({ text: "on screen" });
    await untilIdle(service);

    service.remove(conversationId);

    // Not a snapshot pointing at a row that no longer exists.
    expect(service.snapshot().conversation).toBeNull();
    expect(service.snapshot().messages).toEqual([]);
  });

  it("stops the turn it was answering rather than writing into a hole", async () => {
    const service = serviceWith(scriptedThenHangs(CREATED, { kind: "text_delta", text: "mid" }));
    const conversationId = await service.send({ text: "delete me mid-answer" });
    for (let attempt = 0; attempt < 100 && service.snapshot().text === ""; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }

    expect(service.remove(conversationId)).toBe(true);
    await untilIdle(service);

    expect(service.snapshot().status).toBe("idle");
    expect(service.snapshot().streamingConversationId).toBeNull();
    expect(store.loadConversation(conversationId)).toBeUndefined();
  });

  it("says when there was nothing to delete", () => {
    const service = serviceWith(scripted(CREATED, COMPLETED));

    expect(service.remove("id-missing")).toBe(false);
  });
});
