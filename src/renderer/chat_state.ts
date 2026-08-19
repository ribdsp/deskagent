import type { ChatMessage, ChatSnapshot, ChatUpdate } from "../bridge";

/**
 * Folding a turn into something the panel can draw.
 *
 * Every stateful decision the chat UI makes lives here, in one pure function, because
 * this is the layer that fails quietly: a delta filed under the wrong conversation and a
 * turn that forgets to stop streaming both render as a perfectly plausible screen. The
 * components downstream only read fields.
 *
 * The main process is the authority -- this never invents state, it only carries what
 * arrived on `onUpdate` forward from the last snapshot.
 */

export interface ChatView extends ChatSnapshot {
  /**
   * Something worth saying that has no place in the transcript.
   *
   * A failure is normally stored as a part of the answer, so it draws itself. This is for
   * the case where nothing was stored at all and silence would read as "nothing happened".
   */
  readonly notice: string | null;
}

/** Starting point: a snapshot from main, with nothing yet to announce. */
export function viewOf(snapshot: ChatSnapshot): ChatView {
  return { ...snapshot, notice: null };
}

/**
 * Whether the running turn is answering the conversation on screen.
 *
 * What the composer's stop button and the streaming cursor key off. A turn running in
 * another conversation is still running -- it just is not this view's business to draw.
 */
export function isAnsweringHere(view: ChatView): boolean {
  return view.conversation !== null && view.streamingConversationId === view.conversation.id;
}

/** Whether an update is about the conversation being looked at. */
function isForView(view: ChatView, conversationId: string): boolean {
  return view.conversation?.id === conversationId;
}

/**
 * Appends a message unless the transcript already has it.
 *
 * Hearing about the same message twice is normal, not exceptional: a snapshot is computed
 * in the main process a moment before it arrives here, so an update emitted in between is
 * replayed on top of a snapshot that already contains it. Appending blindly is how an
 * answer ends up on screen twice after a reload.
 */
function withMessage(
  messages: readonly ChatMessage[],
  message: ChatMessage,
): readonly ChatMessage[] {
  return messages.some((row) => row.id === message.id) ? messages : [...messages, message];
}

export function applyUpdate(view: ChatView, update: ChatUpdate): ChatView {
  switch (update.kind) {
    case "user_message": {
      // A blank panel adopts whatever conversation `send` decided on: that is how the
      // first question of a new conversation finds a home. Anything else belongs to a
      // conversation this view is not showing.
      if (view.conversation !== null && !isForView(view, update.conversationId)) return view;

      return {
        ...view,
        // Carried through every time, not just the first: the row holds the title `send`
        // derived from this question, and its fresh `updatedAt`.
        conversation: update.conversation,
        messages: withMessage(view.messages, update.message),
      };
    }

    case "turn_started":
      return {
        ...view,
        status: "streaming",
        streamingConversationId: update.conversationId,
        // Left behind, the previous answer's tail would be drawn again beneath the new
        // question, as if the model had started by repeating itself.
        reasoning: "",
        text: "",
        notice: null,
      };

    case "reasoning_delta":
      if (!isForView(view, update.conversationId)) return view;
      return { ...view, reasoning: view.reasoning + update.text };

    case "text_delta":
      if (!isForView(view, update.conversationId)) return view;
      return { ...view, text: view.text + update.text };

    case "turn_finished": {
      const here = isForView(view, update.conversationId);

      return {
        ...view,
        // Success, failure and cancellation all arrive here, so streaming state is
        // cleared in exactly one place -- including for a turn that was answering
        // somewhere else, which still leaves the service idle.
        status: "idle",
        streamingConversationId: null,
        // Dropped in the same step the transcript gains the answer. Keeping both is how
        // the last answer ends up on screen twice.
        reasoning: "",
        text: "",
        messages:
          here && update.message !== null
            ? withMessage(view.messages, update.message)
            : view.messages,
        // A failure with no stored message has nowhere to be drawn. Note it regardless of
        // which conversation it was: the turn was still the user's.
        notice: update.error !== null && update.message === null ? update.error : view.notice,
      };
    }

    default:
      // Unreachable while both sides share the type. A renderer that throws here would
      // white-screen over an update it merely did not recognise.
      return view;
  }
}
