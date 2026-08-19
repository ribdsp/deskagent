import { z } from "zod";
import { MESSAGE_ROLES, PART_KINDS } from "../../db/schema";
import { CHANNELS } from "../channel_names";
import { defineChannel, definePush } from "../validate";

/**
 * Chatting: the one thing the renderer asks for that takes minutes rather than
 * milliseconds.
 *
 * `chat:send` returns as soon as the question is written down and the stream is
 * running -- not when the answer is finished. Everything after that arrives on
 * `chat:update`, and `chat:state` is the catch-up call for a panel that was closed
 * or reloaded while an answer was still arriving.
 */

/** How many images ride along with one question. A guard, not a product decision. */
const IMAGE_LIMIT = 8;

/**
 * Roughly 6 MB of base64.
 *
 * The cap exists because a data URL crosses IPC as one string in one message: a paste
 * of something enormous would block the main process mid-copy. The composer checks the
 * size first and says so properly; this is the backstop behind it.
 */
const IMAGE_DATA_URL_LIMIT = 8_000_000;

const imageDataUrl = z.string().startsWith("data:image/").max(IMAGE_DATA_URL_LIMIT);

export const chatSend = defineChannel(
  CHANNELS.chatSend,
  z.object({
    /** Absent starts a new conversation, titled from the question. */
    conversationId: z.string().min(1).optional(),
    text: z.string(),
    images: z.array(imageDataUrl).max(IMAGE_LIMIT).optional(),
  }),
  /** The conversation the question landed in, new or continued. */
  z.string(),
);

export const chatCancel = defineChannel(CHANNELS.chatCancel, z.void(), z.void());

const storedPart = z.object({
  id: z.number().int(),
  ordinal: z.number().int(),
  kind: z.enum(PART_KINDS),
  text: z.string().nullable(),
  /** Whatever the tool that produced it wrote. Rendered by kind, never evaluated. */
  payload: z.unknown(),
});

const storedMessage = z.object({
  id: z.string(),
  conversationId: z.string(),
  role: z.enum(MESSAGE_ROLES),
  ordinal: z.number().int(),
  createdAt: z.date(),
  parts: z.array(storedPart).readonly(),
});

const storedConversation = z.object({
  id: z.string(),
  title: z.string(),
  createdAt: z.date(),
  updatedAt: z.date(),
});

const chatSnapshot = z.object({
  conversation: storedConversation.nullable(),
  messages: z.array(storedMessage).readonly(),
  status: z.enum(["idle", "streaming"]),
  /** Which conversation is being answered, which need not be the one on screen. */
  streamingConversationId: z.string().nullable(),
  /** What has arrived this turn, so a reopened panel does not show a gap. */
  reasoning: z.string(),
  text: z.string(),
});

export const chatState = defineChannel(CHANNELS.chatState, z.void(), chatSnapshot);

/**
 * Opens a conversation, or clears the panel for a new one.
 *
 * Answers with the whole snapshot rather than an acknowledgement: the panel has nothing
 * to show between "opened" and "here is what is in it", so making it two calls would
 * only add a frame of blank.
 */
export const chatOpen = defineChannel(
  CHANNELS.chatOpen,
  /** Null means the blank panel a new conversation starts from. */
  z.string().min(1).nullable(),
  chatSnapshot,
);

/** How many rows the sidebar may ask for at once. */
const LIST_LIMIT = 200;

export const chatList = defineChannel(
  CHANNELS.chatList,
  z.object({ limit: z.number().int().positive().max(LIST_LIMIT).optional() }).optional(),
  z.array(storedConversation).readonly(),
);

/** How long a title the sidebar will store. Longer is not a title, it is a message. */
const TITLE_LIMIT = 200;

export const chatRename = defineChannel(
  CHANNELS.chatRename,
  z.object({ conversationId: z.string().min(1), title: z.string().min(1).max(TITLE_LIMIT) }),
  /** False when there was no such conversation. */
  z.boolean(),
);

export const chatDelete = defineChannel(
  CHANNELS.chatDelete,
  z.string().min(1),
  z.boolean(),
);

export const chatUpdate = definePush(
  CHANNELS.chatUpdate,
  z.discriminatedUnion("kind", [
    z.object({
      kind: z.literal("user_message"),
      conversationId: z.string(),
      conversation: storedConversation,
      message: storedMessage,
    }),
    z.object({ kind: z.literal("turn_started"), conversationId: z.string() }),
    z.object({
      kind: z.literal("reasoning_delta"),
      conversationId: z.string(),
      text: z.string(),
    }),
    z.object({ kind: z.literal("text_delta"), conversationId: z.string(), text: z.string() }),
    z.object({
      kind: z.literal("turn_finished"),
      conversationId: z.string(),
      message: storedMessage.nullable(),
      /** Null for a completed turn and for a cancelled one alike. */
      error: z.string().nullable(),
    }),
  ]),
);
