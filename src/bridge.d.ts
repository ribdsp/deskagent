import type { ChatSnapshot, ChatUpdate, SendInput } from "./conversation/turn";
import type { StoredConversation, StoredMessage, StoredPart } from "./conversation/store";

/**
 * The renderer's entire view of the app.
 *
 * The chat types are re-exported from the main-process modules that define them rather
 * than restated here, so a change to what a turn produces cannot silently disagree with
 * what the panel expects. These are types only: nothing in this file is emitted, and the
 * preload bundle stays free of everything they come from.
 */
export type { ChatSnapshot, ChatUpdate };

/** A row in the history list. */
export type ChatConversation = StoredConversation;
export type ChatMessage = StoredMessage;
export type ChatPart = StoredPart;

/** What the composer sends. A question is text, images, or both. */
export type ChatSendInput = SendInput;

export interface DeskagentBridge {
  readonly versions: {
    readonly electron: string;
    readonly chrome: string;
    readonly node: string;
  };
  readonly panel: {
    /** Hides the panel. The session, and any answer still streaming, continues. */
    hide(): Promise<void>;
  };
  readonly chat: {
    /**
     * Asks a question. Resolves with the conversation id once it is written down and
     * the stream has started -- long before the answer is finished.
     *
     * Rejects when a turn is already running, or when there is nothing to send.
     */
    send(input: ChatSendInput): Promise<string>;
    /** Stops the running turn. Whatever arrived is kept, and is not marked an error. */
    cancel(): Promise<void>;
    /** Everything needed to draw the panel from nothing, including a turn in flight. */
    state(): Promise<ChatSnapshot>;
    /**
     * Shows another conversation, or a blank panel when null, and answers with what to
     * draw. A turn already running is left alone -- it finishes into its own transcript.
     */
    open(conversationId: string | null): Promise<ChatSnapshot>;
    /** The history list, newest first. */
    list(options?: { limit?: number }): Promise<readonly ChatConversation[]>;
    /** False when there was no such conversation. */
    rename(conversationId: string, title: string): Promise<boolean>;
    /** Deletes it and everything said in it, stopping the turn if it was answering. */
    remove(conversationId: string): Promise<boolean>;
    /** Deltas and the end of a turn. Returns the unsubscribe. */
    onUpdate(listener: (update: ChatUpdate) => void): () => void;
  };
}

declare global {
  interface Window {
    /** Absent only if the preload script failed to load, which the UI says out loud. */
    readonly deskagent?: DeskagentBridge;
  }
}
