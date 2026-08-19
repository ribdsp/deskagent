/**
 * Schema versions, applied in order, recorded in SQLite's own `user_version`.
 *
 * Hand-written rather than generated into a `drizzle/` folder, because a generated
 * folder has to be *found* at runtime: in dev it sits next to the source, in a
 * packaged app it is inside (or beside) the asar, and getting that path wrong fails
 * at the worst possible moment -- first launch on someone else's machine. Statements
 * compiled into the bundle cannot go missing.
 *
 * The cost is that `schema.ts` and this file must agree. That is not left to
 * discipline: `tests/db/migrations.test.ts` compares the migrated database against
 * every column drizzle believes in, and fails when they drift.
 *
 * Migrations are history. Once a version has shipped, its statements do not change;
 * a correction is a new version.
 */

/** Just enough of better-sqlite3 to migrate, so this is testable in isolation. */
export interface MigratableDatabase {
  pragma(source: string, options?: { simple?: boolean }): unknown;
  exec(source: string): unknown;
}

export interface Migration {
  readonly version: number;
  readonly statements: readonly string[];
}

export const MIGRATIONS: readonly Migration[] = [
  {
    version: 1,
    statements: [
      // STRICT: SQLite otherwise accepts a date string in an integer column and
      // hands it back later as a string, which is the kind of bug that surfaces as
      // "the history sorted itself wrongly" months after the write.
      `CREATE TABLE conversations (
         id TEXT PRIMARY KEY,
         title TEXT NOT NULL,
         created_at INTEGER NOT NULL,
         updated_at INTEGER NOT NULL
       ) STRICT`,
      "CREATE INDEX conversations_updated_at_idx ON conversations (updated_at)",
      `CREATE TABLE messages (
         id TEXT PRIMARY KEY,
         conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
         role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
         ordinal INTEGER NOT NULL,
         created_at INTEGER NOT NULL
       ) STRICT`,
      // Also the lookup index for loading a conversation: the leftmost column of a
      // composite index is usable on its own.
      `CREATE UNIQUE INDEX messages_conversation_ordinal_unique
         ON messages (conversation_id, ordinal)`,
      `CREATE TABLE message_parts (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
         ordinal INTEGER NOT NULL,
         kind TEXT NOT NULL CHECK (kind IN (
           'text', 'reasoning', 'image', 'tool_call', 'tool_result', 'citation', 'error'
         )),
         text TEXT,
         payload TEXT
       ) STRICT`,
      `CREATE UNIQUE INDEX message_parts_message_ordinal_unique
         ON message_parts (message_id, ordinal)`,
    ],
  },
];

export const LATEST_SCHEMA_VERSION: number = MIGRATIONS.reduce(
  (highest, migration) => Math.max(highest, migration.version),
  0,
);

/** The version a database is already at. Fresh databases report 0. */
export function schemaVersionOf(database: MigratableDatabase): number {
  const version = database.pragma("user_version", { simple: true });
  return typeof version === "number" ? version : Number(version ?? 0);
}

/**
 * Brings a database up to `LATEST_SCHEMA_VERSION` and returns the version it is now
 * at. Safe to call on every launch: versions already applied are skipped.
 *
 * Each version is one transaction, so a statement that fails leaves the database at
 * the previous version rather than half-way into a new one -- a half-migrated file is
 * a file the next launch cannot reason about.
 */
export function applyMigrations(database: MigratableDatabase): number {
  const startingVersion = schemaVersionOf(database);

  for (const migration of MIGRATIONS) {
    if (migration.version <= startingVersion) continue;

    database.exec("BEGIN");
    try {
      for (const statement of migration.statements) database.exec(statement);
      // Cannot be parameterised -- PRAGMA takes a literal. The value is a number
      // from this file, never from input.
      database.pragma(`user_version = ${migration.version}`);
      database.exec("COMMIT");
    } catch (error: unknown) {
      database.exec("ROLLBACK");
      throw error;
    }
  }

  return schemaVersionOf(database);
}
