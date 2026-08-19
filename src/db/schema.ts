/**
 * What a conversation is, on disk.
 *
 * Three tables, shaped by the one thing this app promises that a web chat does not:
 * closing the panel must not lose anything. A turn is therefore something that gets
 * written down, not something that lives only in a React tree.
 *
 * A message is a row and its *content* is rows -- `message_parts` -- because a single
 * assistant turn is already several things at once: reasoning summary, answer text,
 * and later a tool call, its result, and citations. Flattening that into one text
 * column would mean re-parsing it forever.
 *
 * The `grants` and `audit` tables the permission gate needs are deliberately absent:
 * they arrive with the gate itself, where their real columns are known, rather than
 * being guessed at now.
 */

import { index, integer, sqliteTable, text, uniqueIndex } from "drizzle-orm/sqlite-core";

/** Who produced a message. `tool` is a result coming back, not the model asking. */
export const MESSAGE_ROLES = ["user", "assistant", "system", "tool"] as const;
export type MessageRole = (typeof MESSAGE_ROLES)[number];

/**
 * The kinds of content a message can carry.
 *
 * All of them are listed from the start, including the ones only P3 will write:
 * SQLite cannot widen a CHECK constraint without rebuilding the table, and a
 * rebuild is a worse thing to own than a few kinds that are not written yet.
 */
export const PART_KINDS = [
  "text",
  "reasoning",
  "image",
  "tool_call",
  "tool_result",
  "citation",
  "error",
] as const;
export type PartKind = (typeof PART_KINDS)[number];

export const conversations = sqliteTable(
  "conversations",
  {
    id: text("id").primaryKey(),
    title: text("title").notNull(),
    createdAt: integer("created_at", { mode: "timestamp_ms" }).notNull(),
    /** Bumped on every appended message, so the sidebar can order by recency. */
    updatedAt: integer("updated_at", { mode: "timestamp_ms" }).notNull(),
  },
  (table) => [index("conversations_updated_at_idx").on(table.updatedAt)],
);

export const messages = sqliteTable(
  "messages",
  {
    id: text("id").primaryKey(),
    conversationId: text("conversation_id")
      .notNull()
      .references(() => conversations.id, { onDelete: "cascade" }),
    role: text("role", { enum: MESSAGE_ROLES }).notNull(),
    /**
     * Position in the conversation. Explicit rather than inferred from `created_at`,
     * because two messages can land in the same millisecond and a transcript that
     * reorders itself is a transcript nobody trusts.
     */
    ordinal: integer("ordinal").notNull(),
    createdAt: integer("created_at", { mode: "timestamp_ms" }).notNull(),
  },
  (table) => [
    uniqueIndex("messages_conversation_ordinal_unique").on(table.conversationId, table.ordinal),
  ],
);

export const messageParts = sqliteTable(
  "message_parts",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    messageId: text("message_id")
      .notNull()
      .references(() => messages.id, { onDelete: "cascade" }),
    ordinal: integer("ordinal").notNull(),
    kind: text("kind", { enum: PART_KINDS }).notNull(),
    /** The words, for `text` and `reasoning`. Null for everything else. */
    text: text("text"),
    /**
     * Everything that is not prose: an image reference, a tool call's arguments, a
     * citation's url and title. JSON, because its shape belongs to the tool that
     * produced it and the database has no business knowing it.
     */
    payload: text("payload"),
  },
  (table) => [
    uniqueIndex("message_parts_message_ordinal_unique").on(table.messageId, table.ordinal),
  ],
);

export type ConversationRow = typeof conversations.$inferSelect;
export type MessageRow = typeof messages.$inferSelect;
export type MessagePartRow = typeof messageParts.$inferSelect;
