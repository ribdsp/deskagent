/**
 * Opening the database, with the pragmas that make it survive being a desktop app.
 *
 * No Electron import: the caller passes a path. That keeps this openable against a
 * temporary file in a unit test, and keeps `app.getPath("userData")` -- the only part
 * that needs Electron -- in `main.ts`.
 */

import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { type BetterSQLite3Database, drizzle } from "drizzle-orm/better-sqlite3";
import { LATEST_SCHEMA_VERSION, applyMigrations } from "./migrations";
import * as schema from "./schema";

export type DeskagentDatabase = BetterSQLite3Database<typeof schema>;

export interface OpenedDatabase {
  /** Typed query builder, for everything the app does. */
  readonly db: DeskagentDatabase;
  /** The raw handle, for pragmas and the things drizzle has no opinion about. */
  readonly sqlite: Database.Database;
  readonly schemaVersion: number;
  readonly filePath: string;
  close(): void;
}

/** Passed instead of a path to get a throwaway database that never touches disk. */
export const IN_MEMORY = ":memory:";

/**
 * Opens (creating if needed) the history database and migrates it.
 *
 * Throws if the file cannot be opened or migrated. That is deliberate: a chat app
 * whose history silently failed to open would keep taking messages and lose them,
 * which is worse than saying so at startup.
 */
export function openDatabase(filePath: string): OpenedDatabase {
  if (filePath !== IN_MEMORY) {
    // First launch has no %APPDATA%\deskagent yet, and SQLite does not create
    // directories -- it just fails with SQLITE_CANTOPEN.
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
  }

  const sqlite = new Database(filePath);

  // Cascades are declared in the schema but SQLite ignores them unless this is on,
  // per connection: deleting a conversation would leave its messages behind forever.
  sqlite.pragma("foreign_keys = ON");

  if (filePath !== IN_MEMORY) {
    // A reader (the UI listing history) and a writer (a streaming turn) overlap
    // constantly here; WAL is what stops the read from blocking the write.
    sqlite.pragma("journal_mode = WAL");
    // The panel is one process, but a second launch can briefly overlap the first
    // during a restart. Wait rather than throw SQLITE_BUSY at the user.
    sqlite.pragma("busy_timeout = 5000");
  }

  let schemaVersion: number;
  try {
    schemaVersion = applyMigrations(sqlite);
  } catch (error: unknown) {
    // Do not leave a handle open on a database this process has decided it cannot
    // use; on Windows that also keeps the file locked against a repair attempt.
    sqlite.close();
    throw error;
  }

  return {
    db: drizzle(sqlite, { schema }),
    sqlite,
    schemaVersion,
    filePath,
    close(): void {
      // Closing checkpoints the WAL, so the next launch does not have to replay it.
      sqlite.close();
    },
  };
}

export { LATEST_SCHEMA_VERSION };
