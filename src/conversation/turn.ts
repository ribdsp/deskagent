/**
 * One turn, from a typed question to a stored answer.
 *
 * This is the piece that makes the panel disposable. A turn is owned by the main
 * process: `send()` writes the question down, starts the stream, and returns -- the
 * stream itself runs detached, so hiding the window, or reloading the renderer and
 * taking every listener with it, cannot interrupt an answer. Whatever arrives is
 * written to the transcript regardless of whether anybody is watching.
 *
 * Deltas are broadcast for the live view *and* buffered here, so a panel that was
 * closed mid-answer can repaint itself from `snapshot()` alone rather than showing a
 * gap until the turn ends.
 *
 * The provider is injected as one function. Everything about HTTP, SSE and retries
 * lives behind it, which is what lets these rules be tested against a scripted stream
 * instead of a socket.
 */

import { ConversationNotFoundError } from "./store";
import type { StoredConversation, StoredMessage } from "./store";
import type { ConversationStore, NewPart } from "./store";
import type { TurnContent, TurnMessage } from "../provider/responses_request";
import type { TurnEvent } from "../provider/responses_stream";

export type TurnStatus = "idle" | "streaming";

/** Everything the panel needs to draw itself from nothing. */
export interface ChatSnapshot {
  /** The conversation being looked at, which is not always the one being answered. */
  readonly conversation: StoredConversation | null;
  readonly messages: readonly StoredMessage[];
  readonly status: TurnStatus;
  /**
   * Which conversation the running turn belongs to, or null when nothing is running.
   *
   * The panel needs this because looking away from a streaming answer is allowed: it is
   * how "a turn is still going, elsewhere" can be shown without pretending the deltas
   * belong to whatever is on screen.
   */
  readonly streamingConversationId: string | null;
  /** The reasoning received so far. Empty unless the turn belongs to this view. */
  readonly reasoning: string;
  /** The answer received so far. Empty unless the turn belongs to this view. */
  readonly text: string;
}

/**
 * What the renderer is told as a turn happens.
 *
 * Success, failure and cancellation all end in `turn_finished`, so the renderer clears
 * its streaming state in exactly one place instead of three.
 */
export type ChatUpdate =
  | {
      readonly kind: "user_message";
      readonly conversationId: string;
      readonly conversation: StoredConversation;
      readonly message: StoredMessage;
    }
  | { readonly kind: "turn_started"; readonly conversationId: string }
  | { readonly kind: "reasoning_delta"; readonly conversationId: string; readonly text: string }
  | { readonly kind: "text_delta"; readonly conversationId: string; readonly text: string }
  | {
      readonly kind: "turn_finished";
      readonly conversationId: string;
      /** The stored answer, or null when there was nothing worth storing. */
      readonly message: StoredMessage | null;
      /** Why it ended badly. Null for a completed turn *and* for a cancelled one. */
      readonly error: string | null;
    };

export interface SendInput {
  /** Continues this conversation. A new one is started when absent. */
  readonly conversationId?: string;
  readonly text: string;
  /** Data URLs, pasted or dropped into the composer. */
  readonly images?: readonly string[];
}

/** Asks the provider for an answer. Aborting the signal must end the iteration. */
export type SendTurn = (
  messages: readonly TurnMessage[],
  signal: AbortSignal,
) => AsyncIterable<TurnEvent>;

export interface TurnService {
  snapshot(): ChatSnapshot;
  /** Resolves once the question is stored and the stream is running, not when it ends. */
  send(input: SendInput): Promise<string>;
  cancel(): void;
  /**
   * Looks at a conversation, or at a blank panel when null, and returns what to draw.
   *
   * One call rather than a set-then-read pair, because the panel has nothing useful to
   * show in between. A turn already running is left alone.
   */
  open(conversationId: string | null): ChatSnapshot;
  /** Newest first. What the history list is built from. */
  list(options?: { limit?: number }): readonly StoredConversation[];
  /** False when there was no such conversation. */
  rename(conversationId: string, title: string): boolean;
  /**
   * Deletes a conversation and everything said in it.
   *
   * Stops the turn first if this is the conversation being answered -- the alternative
   * is an answer arriving with nowhere to be written.
   */
  remove(conversationId: string): boolean;
  subscribe(listener: (update: ChatUpdate) => void): () => void;
}

export interface TurnServiceDeps {
  readonly store: ConversationStore;
  readonly sendTurn: SendTurn;
}

/** A turn was asked for while one was still running. */
export class TurnBusyError extends Error {
  constructor() {
    super("a turn is already running");
    this.name = "TurnBusyError";
  }
}

/** Nothing was asked. Not an error worth writing to the transcript. */
export class EmptyTurnError extends Error {
  constructor() {
    super("there is nothing to send");
    this.name = "EmptyTurnError";
  }
}

/** Shown when a turn completed without the model saying anything. */
const EMPTY_ANSWER = "the model returned an empty answer";

/** How much of the first question becomes the conversation title. */
const TITLE_LENGTH = 60;

function titleFrom(text: string): string | undefined {
  const collapsed = text.replace(/\s+/g, " ").trim();
  if (collapsed === "") return undefined;
  return collapsed.length <= TITLE_LENGTH
    ? collapsed
    : `${collapsed.slice(0, TITLE_LENGTH).trimEnd()}…`;
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

/**
 * Reads an image part back out of the transcript.
 *
 * A payload that cannot be understood is dropped rather than thrown: one bad row from
 * an older schema should cost the user that picture, not every future turn in the
 * conversation it appears in.
 */
function imageContent(payload: unknown): TurnContent | undefined {
  if (typeof payload === "object" && payload !== null && "dataUrl" in payload) {
    const { dataUrl } = payload as { dataUrl: unknown };
    if (typeof dataUrl === "string" && dataUrl !== "") return { kind: "image", dataUrl };
  }
  console.error("[conversation] skipped an image part with an unreadable payload");
  return undefined;
}

/**
 * Turns a stored transcript into what the model is allowed to see.
 *
 * Reasoning summaries are for the person reading and are never handed back -- they are
 * a rendering of the model's own thinking, not context it asked for. Error parts are
 * dropped for a blunter reason: the model never said them. A message left with no
 * content at all is dropped too, because the request builder refuses one, which would
 * otherwise let a single failed turn poison every turn after it.
 */
function toTurnMessages(messages: readonly StoredMessage[]): TurnMessage[] {
  const result: TurnMessage[] = [];
  for (const message of messages) {
    if (message.role !== "user" && message.role !== "assistant") continue;

    const content: TurnContent[] = [];
    for (const part of message.parts) {
      if (part.kind === "text") {
        if (part.text) content.push({ kind: "text", text: part.text });
      } else if (part.kind === "image") {
        const image = imageContent(part.payload);
        if (image) content.push(image);
      }
    }

    if (content.length > 0) result.push({ role: message.role, content });
  }
  return result;
}

export function createTurnService({ store, sendTurn }: TurnServiceDeps): TurnService {
  const listeners = new Set<(update: ChatUpdate) => void>();
  /** What the panel is showing. Moves when a conversation is opened or sent to. */
  let viewedConversationId: string | null = null;
  /** What the turn is answering. Independent of the view, on purpose. */
  let streamingConversationId: string | null = null;
  let status: TurnStatus = "idle";
  let reasoning = "";
  let text = "";
  let controller: AbortController | null = null;

  function emit(update: ChatUpdate): void {
    for (const listener of [...listeners]) {
      try {
        listener(update);
      } catch (error: unknown) {
        // A renderer that has gone away must not be able to abort a turn.
        console.error("[conversation] a chat listener threw", error);
      }
    }
  }

  function snapshot(): ChatSnapshot {
    const transcript = viewedConversationId
      ? store.loadConversation(viewedConversationId)
      : undefined;
    // The buffers describe one conversation. Handing them over while the panel is
    // looking at another is how a half-finished answer gets drawn under the wrong
    // question, so they are only filled when the two agree.
    const isLive = streamingConversationId !== null && streamingConversationId === viewedConversationId;
    return {
      conversation: transcript?.conversation ?? null,
      messages: transcript?.messages ?? [],
      status,
      streamingConversationId,
      reasoning: isLive ? reasoning : "",
      text: isLive ? text : "",
    };
  }

  /** The parts of an answer, in the order the panel renders them. */
  function answerParts(failure: string | null): NewPart[] {
    const parts: NewPart[] = [];
    if (reasoning !== "") parts.push({ kind: "reasoning", text: reasoning });
    if (text !== "") parts.push({ kind: "text", text });
    if (failure !== null) parts.push({ kind: "error", text: failure });
    return parts;
  }

  /**
   * Ends the turn: stores whatever arrived, then clears the live buffers.
   *
   * Partial text is kept deliberately. A stream that broke after half a sentence still
   * showed the user that half, and deleting it would look like the app lost it.
   */
  function finish(conversationId: string, failure: string | null): void {
    const parts = answerParts(failure);
    let message: StoredMessage | null = null;
    if (parts.length > 0) {
      try {
        message = store.appendMessage({ conversationId, role: "assistant", parts });
      } catch (error: unknown) {
        // A conversation deleted while its answer was in flight is a thing the user
        // asked for, not a fault. Anything else is worth a log rather than a throw into
        // a detached promise nobody can catch.
        if (!(error instanceof ConversationNotFoundError)) {
          console.error("[conversation] could not store the answer", error);
        }
      }
    }

    reasoning = "";
    text = "";
    status = "idle";
    streamingConversationId = null;
    controller = null;
    emit({ kind: "turn_finished", conversationId, message, error: failure });
  }

  async function run(conversationId: string, transcript: readonly TurnMessage[]): Promise<void> {
    const signal = controller?.signal ?? new AbortController().signal;

    let failure: string | null = null;
    try {
      for await (const event of sendTurn(transcript, signal)) {
        if (event.kind === "reasoning_delta") {
          reasoning += event.text;
          emit({ kind: "reasoning_delta", conversationId, text: event.text });
        } else if (event.kind === "text_delta") {
          text += event.text;
          emit({ kind: "text_delta", conversationId, text: event.text });
        } else if (event.kind === "failed") {
          failure = event.message;
          break;
        }
        // `started` and `completed` carry nothing the panel needs beyond what it has.
      }
      if (failure === null && reasoning === "" && text === "") failure = EMPTY_ANSWER;
    } catch (error: unknown) {
      // Stopping is a decision, not a fault: it leaves the transcript unmarked.
      failure = isAbortError(error) || signal.aborted ? null : describe(error);
    }

    finish(conversationId, failure);
  }

  return {
    snapshot,

    async send(input): Promise<string> {
      if (status === "streaming") throw new TurnBusyError();

      const question = input.text.trim();
      const images = input.images ?? [];
      // An image with no words is a real question -- "what is this?" is implied by the
      // act of pasting a screenshot.
      if (question === "" && images.length === 0) throw new EmptyTurnError();

      const conversation =
        (input.conversationId
          ? store.loadConversation(input.conversationId)?.conversation
          : undefined) ?? store.createConversation({ title: titleFrom(question) });

      const parts: NewPart[] = [];
      if (question !== "") parts.push({ kind: "text", text: question });
      for (const dataUrl of images) parts.push({ kind: "image", payload: { dataUrl } });

      const message = store.appendMessage({
        conversationId: conversation.id,
        role: "user",
        parts,
      });

      // Sending somewhere is also looking at it: the question has to appear where it
      // was typed.
      viewedConversationId = conversation.id;
      streamingConversationId = conversation.id;
      status = "streaming";
      reasoning = "";
      text = "";
      controller = new AbortController();
      emit({ kind: "user_message", conversationId: conversation.id, conversation, message });
      // Announced here rather than inside the turn, so "started" means the same thing
      // as `send()` resolving instead of depending on when the provider first yields.
      emit({ kind: "turn_started", conversationId: conversation.id });

      const transcript = toTurnMessages(store.loadConversation(conversation.id)?.messages ?? []);
      // Not awaited: this is the whole point. The answer outlives the caller, and the
      // panel that asked for it.
      void run(conversation.id, transcript);

      return conversation.id;
    },

    cancel(): void {
      controller?.abort();
    },

    open(conversationId): ChatSnapshot {
      if (conversationId !== null && !store.loadConversation(conversationId)) {
        // Only reachable as a bug or a race with a delete. Drawing a blank panel would
        // hide both, and look identical to a conversation with nothing in it.
        throw new ConversationNotFoundError(conversationId);
      }
      viewedConversationId = conversationId;
      return snapshot();
    },

    list(options): readonly StoredConversation[] {
      return store.listConversations(options);
    },

    rename(conversationId, title): boolean {
      return store.renameConversation(conversationId, title);
    },

    remove(conversationId): boolean {
      // Before the row goes: the turn would otherwise finish and try to write its answer
      // into a conversation that is not there any more.
      if (streamingConversationId === conversationId) controller?.abort();

      const deleted = store.deleteConversation(conversationId);
      if (deleted && viewedConversationId === conversationId) viewedConversationId = null;
      return deleted;
    },

    subscribe(listener): () => void {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}
