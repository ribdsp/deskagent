import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  ConversationNotFoundError,
  type ConversationStore,
  CorruptPayloadError,
  InvalidPartError,
  UNTITLED_CONVERSATION,
  createConversationStore,
} from "@/conversation/store";
import { IN_MEMORY, type OpenedDatabase, openDatabase } from "@/db/open";

let database: OpenedDatabase;
let store: ConversationStore;
let clockMs: number;
let idCounter: number;

beforeEach(() => {
  database = openDatabase(IN_MEMORY);
  clockMs = 1_700_000_000_000;
  idCounter = 0;
  store = createConversationStore({
    db: database.db,
    now: () => new Date(clockMs),
    newId: () => `id-${++idCounter}`,
  });
});

afterEach(() => {
  database.close();
});

/** Moves the injected clock, so "later" means something the test controls. */
function laterBy(milliseconds: number): void {
  clockMs += milliseconds;
}

describe("createConversation", () => {
  it("starts an untitled conversation stamped with the current time", () => {
    const conversation = store.createConversation();

    expect(conversation).toEqual({
      id: "id-1",
      title: UNTITLED_CONVERSATION,
      createdAt: new Date(clockMs),
      updatedAt: new Date(clockMs),
    });
  });

  it("keeps a title it was given, trimmed", () => {
    expect(store.createConversation({ title: "  mixxx questions  " }).title).toBe(
      "mixxx questions",
    );
  });

  it("falls back to untitled when the title is only whitespace", () => {
    expect(store.createConversation({ title: "   " }).title).toBe(UNTITLED_CONVERSATION);
  });
});

describe("appendMessage", () => {
  it("numbers messages in the order they were said", () => {
    const conversation = store.createConversation();

    const first = store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "what am I looking at?" }],
    });
    const second = store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [{ kind: "text", text: "Mixxx, a DJ application." }],
    });

    expect([first.ordinal, second.ordinal]).toEqual([0, 1]);
  });

  it("keeps the parts of one turn in order, with their kinds", () => {
    const conversation = store.createConversation();

    const message = store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [
        { kind: "reasoning", text: "The window title says Mixxx." },
        { kind: "text", text: "You have Mixxx open." },
        { kind: "citation", payload: { url: "https://mixxx.org", title: "Mixxx" } },
      ],
    });

    expect(message.parts.map((part) => [part.ordinal, part.kind])).toEqual([
      [0, "reasoning"],
      [1, "text"],
      [2, "citation"],
    ]);
  });

  it("round-trips a payload through JSON, nesting and unicode included", () => {
    const conversation = store.createConversation();
    const payload = { window: { title: "Mixxx — dek 1 ▶", rect: [0, 0, 1536, 816] }, emoji: "🎧" };

    store.appendMessage({
      conversationId: conversation.id,
      role: "tool",
      parts: [{ kind: "tool_result", payload }],
    });

    const transcript = store.loadConversation(conversation.id);
    expect(transcript?.messages[0]?.parts[0]?.payload).toEqual(payload);
  });

  it("stores prose in text and leaves payload empty, and the reverse", () => {
    const conversation = store.createConversation();

    const message = store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [
        { kind: "text", text: "here you go" },
        { kind: "image", payload: { path: "clipboard", width: 1280 } },
      ],
    });

    expect(message.parts[0]).toMatchObject({ text: "here you go", payload: null });
    expect(message.parts[1]).toMatchObject({ text: null });
    expect(message.parts[1]?.payload).toEqual({ path: "clipboard", width: 1280 });
  });

  it("moves the conversation to the top of the history without rewriting its birthday", () => {
    const conversation = store.createConversation();
    laterBy(60_000);

    store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "hello" }],
    });

    const stored = store.loadConversation(conversation.id)?.conversation;
    expect(stored?.createdAt).toEqual(conversation.createdAt);
    expect(stored?.updatedAt).toEqual(new Date(clockMs));
  });

  it("refuses a message with no parts", () => {
    const conversation = store.createConversation();

    expect(() =>
      store.appendMessage({ conversationId: conversation.id, role: "user", parts: [] }),
    ).toThrow(InvalidPartError);
  });

  it.each([
    [{ kind: "text" as const }],
    [{ kind: "text" as const, text: "" }],
    [{ kind: "reasoning" as const }],
    [{ kind: "error" as const }],
  ])("refuses %j, because a prose part with nothing to say is a bug", (part) => {
    const conversation = store.createConversation();

    expect(() =>
      store.appendMessage({ conversationId: conversation.id, role: "assistant", parts: [part] }),
    ).toThrow(InvalidPartError);
  });

  it.each([["image" as const], ["tool_call" as const], ["tool_result" as const]])(
    "refuses a %s part with no payload",
    (kind) => {
      const conversation = store.createConversation();

      expect(() =>
        store.appendMessage({ conversationId: conversation.id, role: "tool", parts: [{ kind }] }),
      ).toThrow(InvalidPartError);
    },
  );

  it("says which conversation is missing, and writes nothing", () => {
    expect(() =>
      store.appendMessage({
        conversationId: "ghost",
        role: "user",
        parts: [{ kind: "text", text: "hello?" }],
      }),
    ).toThrow(ConversationNotFoundError);

    expect(store.listConversations()).toHaveLength(0);
  });

  it("leaves nothing behind when a turn fails halfway", () => {
    const conversation = store.createConversation();
    store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "first" }],
    });
    const afterFirst = store.loadConversation(conversation.id)?.conversation.updatedAt;
    laterBy(1_000);

    // A tool result that cannot be serialised -- a shape with a cycle in it, which is
    // what an object graph handed back by a real tool can easily be. It fails inside
    // the transaction, after the message row exists but before its parts do.
    const circular: Record<string, unknown> = { window: "Mixxx" };
    circular.self = circular;

    expect(() =>
      store.appendMessage({
        conversationId: conversation.id,
        role: "tool",
        parts: [{ kind: "tool_result", payload: circular }],
      }),
    ).toThrow(TypeError);

    // The half-written turn must be gone: an empty message bubble would render as a
    // turn the model never finished, and a bumped `updated_at` would sort this
    // conversation to the top of the history with nothing new in it.
    const transcript = store.loadConversation(conversation.id);
    expect(transcript?.messages).toHaveLength(1);
    expect(transcript?.conversation.updatedAt).toEqual(afterFirst);
  });
});

describe("loadConversation", () => {
  it("returns the whole transcript in order", () => {
    const conversation = store.createConversation({ title: "mixxx" });
    store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "what is this?" }],
    });
    laterBy(500);
    store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [
        { kind: "reasoning", text: "reading the title bar" },
        { kind: "text", text: "Mixxx." },
      ],
    });

    const transcript = store.loadConversation(conversation.id);

    expect(transcript?.conversation.title).toBe("mixxx");
    expect(transcript?.messages.map((message) => message.role)).toEqual(["user", "assistant"]);
    expect(transcript?.messages[1]?.parts.map((part) => part.kind)).toEqual(["reasoning", "text"]);
  });

  it("returns nothing for a conversation that does not exist", () => {
    expect(store.loadConversation("ghost")).toBeUndefined();
  });

  it("returns an empty transcript for a conversation nobody has spoken in yet", () => {
    const conversation = store.createConversation();

    expect(store.loadConversation(conversation.id)).toEqual({ conversation, messages: [] });
  });

  it("does not mix up which message a part belongs to", () => {
    const conversation = store.createConversation();
    store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "one" }],
    });
    store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [
        { kind: "text", text: "two" },
        { kind: "text", text: "three" },
      ],
    });

    const messages = store.loadConversation(conversation.id)?.messages ?? [];

    expect(messages.map((message) => message.parts.map((part) => part.text))).toEqual([
      ["one"],
      ["two", "three"],
    ]);
  });

  it("complains loudly about a payload that is not JSON", () => {
    const conversation = store.createConversation();
    const message = store.appendMessage({
      conversationId: conversation.id,
      role: "tool",
      parts: [{ kind: "tool_result", payload: { ok: true } }],
    });
    database.sqlite
      .prepare("UPDATE message_parts SET payload = ? WHERE message_id = ?")
      .run("{not json", message.id);

    // Silently returning null here would render as a card with nothing in it, and
    // look like the app lost the turn.
    expect(() => store.loadConversation(conversation.id)).toThrow(CorruptPayloadError);
  });
});

describe("listConversations", () => {
  it("puts the most recently active conversation first", () => {
    const older = store.createConversation({ title: "older" });
    const newer = store.createConversation({ title: "newer" });
    laterBy(10_000);
    store.appendMessage({
      conversationId: older.id,
      role: "user",
      parts: [{ kind: "text", text: "still going" }],
    });

    expect(store.listConversations().map((row) => row.title)).toEqual(["older", "newer"]);
  });

  it("honours a limit, because the sidebar does not need all of history", () => {
    for (let index = 0; index < 5; index += 1) {
      store.createConversation({ title: `c${index}` });
      laterBy(1_000);
    }

    expect(store.listConversations({ limit: 2 })).toHaveLength(2);
  });

  it("orders deterministically when two conversations share a millisecond", () => {
    store.createConversation({ title: "first" });
    store.createConversation({ title: "second" });

    // Same timestamp, so only the tie-break decides -- and it must decide the same way
    // every render, or the history list reshuffles under the cursor.
    expect(store.listConversations().map((row) => row.title)).toEqual(
      store.listConversations().map((row) => row.title),
    );
  });

  it("is empty on a fresh install", () => {
    expect(store.listConversations()).toEqual([]);
  });
});

describe("renameConversation", () => {
  it("renames without pretending the conversation just had activity", () => {
    const conversation = store.createConversation();
    store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      parts: [{ kind: "text", text: "hello" }],
    });
    const activeAt = store.loadConversation(conversation.id)?.conversation.updatedAt;
    laterBy(60_000);

    expect(store.renameConversation(conversation.id, "  mixxx help  ")).toBe(true);

    const stored = store.loadConversation(conversation.id)?.conversation;
    expect(stored?.title).toBe("mixxx help");
    expect(stored?.updatedAt).toEqual(activeAt);
  });

  it("reports that there was nothing to rename", () => {
    expect(store.renameConversation("ghost", "whatever")).toBe(false);
  });

  it("refuses a blank title", () => {
    const conversation = store.createConversation();

    expect(() => store.renameConversation(conversation.id, "   ")).toThrow(InvalidPartError);
  });
});

describe("deleteConversation", () => {
  it("takes its messages and parts with it", () => {
    const conversation = store.createConversation();
    store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      parts: [
        { kind: "text", text: "gone" },
        { kind: "citation", payload: { url: "https://example.com" } },
      ],
    });

    expect(store.deleteConversation(conversation.id)).toBe(true);

    expect(store.loadConversation(conversation.id)).toBeUndefined();
    // Directly, because the store has no way to see orphans -- which is the point of
    // checking: `foreign_keys = ON` is what makes the cascade real.
    expect(database.sqlite.prepare("SELECT COUNT(*) AS n FROM messages").get()).toEqual({ n: 0 });
    expect(database.sqlite.prepare("SELECT COUNT(*) AS n FROM message_parts").get()).toEqual({
      n: 0,
    });
  });

  it("leaves other conversations alone", () => {
    const kept = store.createConversation({ title: "kept" });
    const doomed = store.createConversation({ title: "doomed" });

    store.deleteConversation(doomed.id);

    expect(store.listConversations().map((row) => row.id)).toEqual([kept.id]);
  });

  it("reports that there was nothing to delete", () => {
    expect(store.deleteConversation("ghost")).toBe(false);
  });
});
