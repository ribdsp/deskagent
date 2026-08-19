/**
 * Reading and writing conversations.
 *
 * The only place in the app that knows how a turn is spread across three tables.
 * Everything above it -- IPC handlers, the agent loop -- deals in whole messages, so
 * that "a turn survives the panel being closed" is one call rather than a convention
 * every caller has to remember.
 *
 * The clock and the id generator are injected because a store whose output depends on
 * `Date.now()` can only be tested for shape, never for order.
 */

import { randomUUID } from "node:crypto";
import { desc, eq, inArray } from "drizzle-orm";
import type { DeskagentDatabase } from "../db/open";
import {
  type MessageRole,
  type PartKind,
  conversations,
  messageParts,
  messages,
} from "../db/schema";

/** Shown until a turn has happened and something can name the conversation. */
export const UNTITLED_CONVERSATION = "New conversation";

/** Kinds whose content is prose, and which therefore must carry `text`. */
const PROSE_KINDS: ReadonlySet<PartKind> = new Set<PartKind>(["text", "reasoning", "error"]);

export class ConversationNotFoundError extends Error {
  constructor(readonly conversationId: string) {
    super(`no conversation with id ${conversationId}`);
    this.name = "ConversationNotFoundError";
  }
}

export class InvalidPartError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InvalidPartError";
  }
}

export class CorruptPayloadError extends Error {
  constructor(readonly partId: number, cause: unknown) {
    super(`message part ${partId} has a payload that is not JSON`);
    this.name = "CorruptPayloadError";
    this.cause = cause;
  }
}

export interface NewPart {
  readonly kind: PartKind;
  /** Required for `text`, `reasoning` and `error`; ignored otherwise. */
  readonly text?: string;
  /** Required for every other kind. Serialised to JSON as-is. */
  readonly payload?: unknown;
}

export interface StoredPart {
  readonly id: number;
  readonly ordinal: number;
  readonly kind: PartKind;
  readonly text: string | null;
  readonly payload: unknown;
}

export interface StoredMessage {
  readonly id: string;
  readonly conversationId: string;
  readonly role: MessageRole;
  readonly ordinal: number;
  readonly createdAt: Date;
  readonly parts: readonly StoredPart[];
}

export interface StoredConversation {
  readonly id: string;
  readonly title: string;
  readonly createdAt: Date;
  /** When the last message landed, which is what the history list sorts by. */
  readonly updatedAt: Date;
}

export interface ConversationTranscript {
  readonly conversation: StoredConversation;
  readonly messages: readonly StoredMessage[];
}

export interface ConversationStore {
  createConversation(input?: { title?: string }): StoredConversation;
  appendMessage(input: {
    conversationId: string;
    role: MessageRole;
    parts: readonly NewPart[];
  }): StoredMessage;
  listConversations(options?: { limit?: number }): readonly StoredConversation[];
  loadConversation(conversationId: string): ConversationTranscript | undefined;
  renameConversation(conversationId: string, title: string): boolean;
  deleteConversation(conversationId: string): boolean;
}

export interface ConversationStoreDeps {
  readonly db: DeskagentDatabase;
  /** Defaults to the wall clock. Tests hand in something they control. */
  readonly now?: () => Date;
  readonly newId?: () => string;
}

/** How many conversations the sidebar asks for when it does not say. */
const DEFAULT_LIST_LIMIT = 50;

export function createConversationStore({
  db,
  now = () => new Date(),
  newId = randomUUID,
}: ConversationStoreDeps): ConversationStore {
  function readPart(row: {
    id: number;
    ordinal: number;
    kind: PartKind;
    text: string | null;
    payload: string | null;
  }): StoredPart {
    if (row.payload === null) {
      return { id: row.id, ordinal: row.ordinal, kind: row.kind, text: row.text, payload: null };
    }
    try {
      return {
        id: row.id,
        ordinal: row.ordinal,
        kind: row.kind,
        text: row.text,
        payload: JSON.parse(row.payload),
      };
    } catch (error: unknown) {
      // Loud, because the alternative is a card that renders blank and a user who
      // thinks the app lost their turn.
      throw new CorruptPayloadError(row.id, error);
    }
  }

  return {
    createConversation(input = {}): StoredConversation {
      const timestamp = now();
      const row = {
        id: newId(),
        title: input.title?.trim() || UNTITLED_CONVERSATION,
        createdAt: timestamp,
        updatedAt: timestamp,
      };
      db.insert(conversations).values(row).run();
      return row;
    },

    appendMessage({ conversationId, role, parts }): StoredMessage {
      if (parts.length === 0) {
        throw new InvalidPartError("a message needs at least one part");
      }
      for (const part of parts) {
        const needsText = PROSE_KINDS.has(part.kind);
        if (needsText && (part.text ?? "") === "") {
          throw new InvalidPartError(`a ${part.kind} part needs text`);
        }
        if (!needsText && part.payload === undefined) {
          throw new InvalidPartError(`a ${part.kind} part needs a payload`);
        }
      }

      // One transaction: a message whose parts failed to insert would render as an
      // empty bubble, and a conversation whose `updated_at` moved without a message
      // would sort to the top of the history showing nothing new.
      return db.transaction((tx): StoredMessage => {
        const conversation = tx
          .select({ id: conversations.id })
          .from(conversations)
          .where(eq(conversations.id, conversationId))
          .get();
        if (!conversation) throw new ConversationNotFoundError(conversationId);

        const last = tx
          .select({ ordinal: messages.ordinal })
          .from(messages)
          .where(eq(messages.conversationId, conversationId))
          .orderBy(desc(messages.ordinal))
          .limit(1)
          .get();

        const timestamp = now();
        const message = {
          id: newId(),
          conversationId,
          role,
          ordinal: (last?.ordinal ?? -1) + 1,
          createdAt: timestamp,
        };
        tx.insert(messages).values(message).run();

        const partRows = parts.map((part, ordinal) => ({
          messageId: message.id,
          ordinal,
          kind: part.kind,
          text: PROSE_KINDS.has(part.kind) ? (part.text ?? null) : null,
          payload: part.payload === undefined ? null : JSON.stringify(part.payload),
        }));
        const inserted = tx.insert(messageParts).values(partRows).returning().all();

        tx.update(conversations)
          .set({ updatedAt: timestamp })
          .where(eq(conversations.id, conversationId))
          .run();

        return { ...message, parts: inserted.map(readPart) };
      });
    },

    listConversations({ limit = DEFAULT_LIST_LIMIT } = {}): readonly StoredConversation[] {
      return db
        .select()
        .from(conversations)
        // `id` only to break ties: two conversations can share a millisecond, and a
        // history list that reshuffles between renders looks broken.
        .orderBy(desc(conversations.updatedAt), desc(conversations.id))
        .limit(limit)
        .all();
    },

    loadConversation(conversationId): ConversationTranscript | undefined {
      const conversation = db
        .select()
        .from(conversations)
        .where(eq(conversations.id, conversationId))
        .get();
      if (!conversation) return undefined;

      const messageRows = db
        .select()
        .from(messages)
        .where(eq(messages.conversationId, conversationId))
        .orderBy(messages.ordinal)
        .all();

      if (messageRows.length === 0) return { conversation, messages: [] };

      // One query for every part in the conversation rather than one per message: a
      // long transcript would otherwise be hundreds of round trips on the UI thread.
      const partRows = db
        .select()
        .from(messageParts)
        .where(
          inArray(
            messageParts.messageId,
            messageRows.map((row) => row.id),
          ),
        )
        .orderBy(messageParts.ordinal)
        .all();

      const partsByMessage = new Map<string, StoredPart[]>();
      for (const row of partRows) {
        const existing = partsByMessage.get(row.messageId);
        const part = readPart(row);
        if (existing) existing.push(part);
        else partsByMessage.set(row.messageId, [part]);
      }

      return {
        conversation,
        messages: messageRows.map((row) => ({ ...row, parts: partsByMessage.get(row.id) ?? [] })),
      };
    },

    renameConversation(conversationId, title): boolean {
      const trimmed = title.trim();
      if (trimmed === "") throw new InvalidPartError("a conversation title cannot be blank");

      // Deliberately does not touch `updated_at`: renaming is not activity, and the
      // history list orders by when something was last *said*.
      const result = db
        .update(conversations)
        .set({ title: trimmed })
        .where(eq(conversations.id, conversationId))
        .run();
      return result.changes > 0;
    },

    deleteConversation(conversationId): boolean {
      // Messages and parts go with it, by ON DELETE CASCADE -- which is why
      // `foreign_keys = ON` is set when the database is opened.
      const result = db.delete(conversations).where(eq(conversations.id, conversationId)).run();
      return result.changes > 0;
    },
  };
}

export type { MessageRole, PartKind };
