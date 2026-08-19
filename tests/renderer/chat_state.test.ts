import { describe, expect, it } from "vitest";
import type { ChatConversation, ChatMessage } from "@/bridge";
import type { ChatSnapshot, ChatUpdate } from "@/conversation/turn";
import { type ChatView, applyUpdate, isAnsweringHere, viewOf } from "@/renderer/chat_state";

/**
 * How the panel folds a stream of updates into something it can draw.
 *
 * This is the half of the UI that can be wrong without looking wrong: a delta filed
 * under the wrong conversation, or a turn that never clears its streaming state, both
 * render as plausible screens. So it lives in a pure function with tests, and the
 * components stay dumb enough not to need any.
 */

function conversation(id: string, title = "a question"): ChatConversation {
  return { id, title, createdAt: new Date(0), updatedAt: new Date(0) };
}

function message(id: string, conversationId: string, text: string): ChatMessage {
  return {
    id,
    conversationId,
    role: "assistant",
    ordinal: 1,
    createdAt: new Date(0),
    parts: [{ id: 1, ordinal: 0, kind: "text", text, payload: null }],
  };
}

const BLANK: ChatSnapshot = {
  conversation: null,
  messages: [],
  status: "idle",
  streamingConversationId: null,
  reasoning: "",
  text: "",
};

function viewing(id: string, messages: readonly ChatMessage[] = []): ChatView {
  return viewOf({ ...BLANK, conversation: conversation(id), messages });
}

/** Folds a run of updates in order, the way the panel receives them. */
function fold(start: ChatView, ...updates: readonly ChatUpdate[]): ChatView {
  return updates.reduce(applyUpdate, start);
}

describe("viewOf", () => {
  it("carries the snapshot through with nothing to announce", () => {
    expect(viewOf(BLANK)).toEqual({ ...BLANK, notice: null });
  });
});

describe("user_message", () => {
  it("adopts the conversation a question created", () => {
    // The panel was blank: `send` is what decided which conversation this is.
    const created = conversation("c1", "what is this");
    const question = { ...message("m1", "c1", "what is this"), role: "user" as const, ordinal: 0 };

    const next = applyUpdate(viewOf(BLANK), {
      kind: "user_message",
      conversationId: "c1",
      conversation: created,
      message: question,
    });

    expect(next.conversation).toEqual(created);
    expect(next.messages).toEqual([question]);
  });

  it("appends to the conversation already on screen", () => {
    const first = { ...message("m1", "c1", "earlier"), role: "user" as const, ordinal: 0 };
    const second = { ...message("m2", "c1", "later"), role: "user" as const, ordinal: 1 };

    const next = applyUpdate(viewing("c1", [first]), {
      kind: "user_message",
      conversationId: "c1",
      conversation: conversation("c1"),
      message: second,
    });

    expect(next.messages.map((row) => row.id)).toEqual(["m1", "m2"]);
  });

  it("ignores a question asked in a conversation that is not on screen", () => {
    const elsewhere = { ...message("m9", "c2", "other"), role: "user" as const, ordinal: 0 };

    const next = applyUpdate(viewing("c1"), {
      kind: "user_message",
      conversationId: "c2",
      conversation: conversation("c2"),
      message: elsewhere,
    });

    expect(next.conversation?.id).toBe("c1");
    expect(next.messages).toEqual([]);
  });

  it("keeps the title fresh, because the first question names the conversation", () => {
    const renamed = conversation("c1", "titled from the question");

    const next = applyUpdate(viewing("c1"), {
      kind: "user_message",
      conversationId: "c1",
      conversation: renamed,
      message: { ...message("m1", "c1", "q"), role: "user" as const, ordinal: 0 },
    });

    expect(next.conversation?.title).toBe("titled from the question");
  });
});

describe("turn_started", () => {
  it("says which conversation is being answered", () => {
    const next = applyUpdate(viewing("c1"), { kind: "turn_started", conversationId: "c1" });

    expect(next.status).toBe("streaming");
    expect(next.streamingConversationId).toBe("c1");
  });

  it("clears the tail of the previous answer", () => {
    // Left over, the last answer's text would be drawn again under the new question.
    const stale: ChatView = { ...viewing("c1"), reasoning: "old why", text: "old answer" };

    const next = applyUpdate(stale, { kind: "turn_started", conversationId: "c1" });

    expect(next).toMatchObject({ reasoning: "", text: "" });
  });

  it("clears a notice, because something new is happening", () => {
    const withNotice: ChatView = { ...viewing("c1"), notice: "the last one failed" };

    expect(applyUpdate(withNotice, { kind: "turn_started", conversationId: "c1" }).notice).toBeNull();
  });
});

describe("deltas", () => {
  it("accumulates reasoning and text separately", () => {
    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c1" },
      { kind: "reasoning_delta", conversationId: "c1", text: "wei" },
      { kind: "reasoning_delta", conversationId: "c1", text: "ghing" },
      { kind: "text_delta", conversationId: "c1", text: "Yes" },
      { kind: "text_delta", conversationId: "c1", text: ", because" },
    );

    expect(next.reasoning).toBe("weighing");
    expect(next.text).toBe("Yes, because");
  });

  it("drops deltas belonging to a conversation that is not on screen", () => {
    // The turn keeps running in the main process; this panel simply is not its window.
    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c2" },
      { kind: "text_delta", conversationId: "c2", text: "not for you" },
    );

    expect(next.text).toBe("");
    // Still knows a turn is running, and where.
    expect(next).toMatchObject({ status: "streaming", streamingConversationId: "c2" });
  });
});

describe("turn_finished", () => {
  it("files the stored answer and stops streaming", () => {
    const answer = message("m2", "c1", "the whole answer");

    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c1" },
      { kind: "text_delta", conversationId: "c1", text: "the whole" },
      { kind: "turn_finished", conversationId: "c1", message: answer, error: null },
    );

    expect(next.messages).toEqual([answer]);
    // The tail is dropped in the same step the transcript gains it: keeping both is how
    // the last answer renders twice.
    expect(next).toMatchObject({ status: "idle", streamingConversationId: null, text: "" });
  });

  it("stops streaming even for a turn that was answering elsewhere", () => {
    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c2" },
      { kind: "turn_finished", conversationId: "c2", message: message("m2", "c2", "x"), error: null },
    );

    expect(next).toMatchObject({ status: "idle", streamingConversationId: null });
    // And its answer did not leak into the conversation on screen.
    expect(next.messages).toEqual([]);
  });

  it("announces a failure that never reached the transcript", () => {
    // The error is normally a part of the stored message. With no message there is
    // nowhere to draw it, and silence would read as "nothing happened".
    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c1" },
      { kind: "turn_finished", conversationId: "c1", message: null, error: "gateway said no" },
    );

    expect(next.notice).toBe("gateway said no");
  });

  it("says nothing when the failure is already in the transcript", () => {
    const stored = message("m2", "c1", "half an answer");

    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c1" },
      { kind: "turn_finished", conversationId: "c1", message: stored, error: "connection lost" },
    );

    expect(next.notice).toBeNull();
    expect(next.messages).toEqual([stored]);
  });

  it("does not announce a cancellation, which is not a failure", () => {
    const next = fold(
      viewing("c1"),
      { kind: "turn_started", conversationId: "c1" },
      { kind: "turn_finished", conversationId: "c1", message: null, error: null },
    );

    expect(next.notice).toBeNull();
  });
});

describe("hearing the same thing twice", () => {
  // A snapshot is computed in main a moment before it arrives here, so an update emitted
  // in between is replayed on top of a snapshot that already contains it. That is the
  // normal path after a reload, not an edge case.
  it("files an answer once, however many times it is told about it", () => {
    const answer = message("m2", "c1", "the answer");

    const next = fold(
      viewing("c1", [answer]),
      { kind: "turn_finished", conversationId: "c1", message: answer, error: null },
    );

    expect(next.messages).toEqual([answer]);
  });

  it("does not record the same question twice", () => {
    const question = { ...message("m1", "c1", "q"), role: "user" as const, ordinal: 0 };

    const next = applyUpdate(viewing("c1", [question]), {
      kind: "user_message",
      conversationId: "c1",
      conversation: conversation("c1"),
      message: question,
    });

    expect(next.messages).toEqual([question]);
  });
});

describe("isAnsweringHere", () => {
  it("is true only while the running turn belongs to what is on screen", () => {
    const here = fold(viewing("c1"), { kind: "turn_started", conversationId: "c1" });
    const elsewhere = fold(viewing("c1"), { kind: "turn_started", conversationId: "c2" });

    expect(isAnsweringHere(here)).toBe(true);
    expect(isAnsweringHere(elsewhere)).toBe(false);
    expect(isAnsweringHere(viewing("c1"))).toBe(false);
  });

  it("is false on a blank panel, which has no conversation to answer in", () => {
    expect(isAnsweringHere(viewOf(BLANK))).toBe(false);
  });
});

describe("immutability", () => {
  it("never edits the view it was given", () => {
    // The components read this straight out of an atom; a mutated view is a render React
    // has no reason to run.
    const before = viewing("c1");
    const frozen = JSON.stringify(before);

    applyUpdate(before, { kind: "turn_started", conversationId: "c1" });
    applyUpdate(before, { kind: "text_delta", conversationId: "c1", text: "x" });

    expect(JSON.stringify(before)).toBe(frozen);
  });
});
