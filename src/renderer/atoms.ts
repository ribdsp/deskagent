import { atom, useAtomValue, useSetAtom } from "jotai";
import { useCallback, useEffect, useRef } from "react";
import type { ChatConversation, ChatSendInput, ChatSnapshot, ChatUpdate } from "../bridge";
import { type ChatView, applyUpdate, viewOf } from "./chat_state";

/**
 * The panel's state, and the single place that talks to the bridge.
 *
 * Exactly one subscription to `onUpdate` exists, owned by `useChatBridge`. Components
 * read atoms and call the actions it returns; none of them touch `window.deskagent`.
 * That is what keeps a delta from being counted twice by two listeners, and what makes
 * the reducer in `chat_state.ts` the only thing that decides what a turn means.
 */

const EMPTY: ChatView = {
  conversation: null,
  messages: [],
  status: "idle",
  streamingConversationId: null,
  reasoning: "",
  text: "",
  notice: null,
};

/** What is on screen. Written only by `useChatBridge`. */
export const viewAtom = atom<ChatView>(EMPTY);

/** The history list, newest first. */
export const conversationsAtom = atom<readonly ChatConversation[]>([]);

/**
 * False until the first snapshot lands.
 *
 * The difference between "nothing has been said yet" and "we have not asked yet" is one
 * frame of an empty transcript that would otherwise flash on every reload.
 */
export const readyAtom = atom(false);

/** False when the preload script did not load, which the panel says out loud. */
export const hasBridgeAtom = atom(true);

export interface ChatActions {
  /**
   * Asks a question.
   *
   * Resolves false when it was refused -- a turn already running, or nothing to send --
   * which is what lets the composer keep the draft instead of eating it.
   */
  send(input: ChatSendInput): Promise<boolean>;
  cancel(): void;
  /** Shows another conversation, or a blank panel for a new one. */
  open(conversationId: string | null): Promise<void>;
  rename(conversationId: string, title: string): Promise<void>;
  remove(conversationId: string): Promise<void>;
  /** Clears whatever the panel is announcing. */
  dismissNotice(): void;
}

function messageOf(error: unknown): string {
  if (!(error instanceof Error)) return "Something went wrong.";
  // Electron wraps a rejected handler as "Error invoking remote method 'chat:send': ...".
  // The channel name is for a log, not for the person reading the panel.
  return error.message.replace(/^Error invoking remote method '[^']+':\s*/, "");
}

export function useChatBridge(): ChatActions {
  const setView = useSetAtom(viewAtom);
  const setConversations = useSetAtom(conversationsAtom);
  const setReady = useSetAtom(readyAtom);
  const setHasBridge = useSetAtom(hasBridgeAtom);

  /**
   * Updates arriving while a snapshot is in flight.
   *
   * Main computes a snapshot a moment before it reaches us; an update emitted in that gap
   * would be overwritten by the snapshot that does not contain it. Buffered here and
   * replayed on top instead -- safe because the reducer ignores a message it already has.
   */
  const pending = useRef<ChatUpdate[] | null>(null);
  /** Which snapshot request owns the view, so a slow one cannot undo a newer one. */
  const request = useRef(0);

  const announce = useCallback(
    (notice: string) => {
      setView((view) => ({ ...view, notice }));
    },
    [setView],
  );

  const refreshList = useCallback(async () => {
    const chat = window.deskagent?.chat;
    if (!chat) return;
    try {
      setConversations(await chat.list());
    } catch (error: unknown) {
      // The transcript on screen is unaffected; a stale sidebar is not worth a banner.
      console.error("[chat] could not load the history list", error);
    }
  }, [setConversations]);

  /** Runs a call that answers with a snapshot, and adopts it as the view. */
  const adopt = useCallback(
    async (fetch: () => Promise<ChatSnapshot>) => {
      const ticket = (request.current += 1);
      pending.current = [];
      try {
        const snapshot = await fetch();
        // A newer request already owns the view -- and already owns the buffer.
        if (request.current !== ticket) return;
        const buffered = pending.current ?? [];
        pending.current = null;
        setView(buffered.reduce(applyUpdate, viewOf(snapshot)));
        setReady(true);
      } catch (error: unknown) {
        if (request.current === ticket) pending.current = null;
        announce(messageOf(error));
      }
    },
    [announce, setReady, setView],
  );

  useEffect(() => {
    const chat = window.deskagent?.chat;
    if (!chat) {
      setHasBridge(false);
      return;
    }

    let live = true;

    // Subscribed before the snapshot is asked for: the other order drops every update
    // that lands in between.
    const stop = chat.onUpdate((update) => {
      if (!live) return;
      if (pending.current) {
        pending.current.push(update);
        return;
      }
      setView((view) => applyUpdate(view, update));
      // A question or a finished answer changes both the order and the titles in the
      // sidebar, so it is re-read rather than patched in two places.
      if (update.kind === "user_message" || update.kind === "turn_finished") void refreshList();
    });

    void adopt(() => chat.state());
    void refreshList();

    return () => {
      live = false;
      stop();
    };
  }, [adopt, refreshList, setHasBridge, setView]);

  return {
    send: useCallback(
      async (input: ChatSendInput) => {
        const chat = window.deskagent?.chat;
        if (!chat) return false;
        try {
          // Resolves when the question is stored and the stream is running. The question
          // itself appears via `user_message`, so there is nothing to draw optimistically.
          await chat.send(input);
          return true;
        } catch (error: unknown) {
          announce(messageOf(error));
          return false;
        }
      },
      [announce],
    ),

    cancel: useCallback(() => {
      // Whatever arrived is kept and is not marked an error; `turn_finished` does the
      // rest. Nothing to await, and nothing to say if it was already over.
      void window.deskagent?.chat.cancel().catch(() => undefined);
    }, []),

    open: useCallback(
      async (conversationId: string | null) => {
        const chat = window.deskagent?.chat;
        if (!chat) return;
        await adopt(() => chat.open(conversationId));
      },
      [adopt],
    ),

    rename: useCallback(
      async (conversationId: string, title: string) => {
        const chat = window.deskagent?.chat;
        if (!chat) return;
        try {
          await chat.rename(conversationId, title);
          await refreshList();
          // The header reads the title off the view, which the list does not touch.
          setView((view) =>
            view.conversation?.id === conversationId
              ? { ...view, conversation: { ...view.conversation, title } }
              : view,
          );
        } catch (error: unknown) {
          announce(messageOf(error));
        }
      },
      [announce, refreshList, setView],
    ),

    remove: useCallback(
      async (conversationId: string) => {
        const chat = window.deskagent?.chat;
        if (!chat) return;
        try {
          await chat.remove(conversationId);
          await refreshList();
          // Main clears its own view when the conversation on screen is the one deleted,
          // so re-reading is what replaces the transcript with a blank panel. Harmless
          // when it was some other conversation: the snapshot comes back unchanged.
          await adopt(() => chat.state());
        } catch (error: unknown) {
          announce(messageOf(error));
        }
      },
      [adopt, announce, refreshList],
    ),

    dismissNotice: useCallback(() => {
      setView((view) => (view.notice === null ? view : { ...view, notice: null }));
    }, [setView]),
  };
}

/** Read-only access for components, which never write these. */
export function useChatView(): ChatView {
  return useAtomValue(viewAtom);
}

export function useConversations(): readonly ChatConversation[] {
  return useAtomValue(conversationsAtom);
}
