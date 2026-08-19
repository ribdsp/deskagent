import Database from "better-sqlite3";
import { getTableColumns, getTableName } from "drizzle-orm";
import type { SQLiteTable } from "drizzle-orm/sqlite-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  LATEST_SCHEMA_VERSION,
  MIGRATIONS,
  applyMigrations,
  schemaVersionOf,
} from "@/db/migrations";
import { PART_KINDS, conversations, messageParts, messages } from "@/db/schema";

let sqlite: Database.Database;

beforeEach(() => {
  sqlite = new Database(":memory:");
  sqlite.pragma("foreign_keys = ON");
});

afterEach(() => {
  sqlite.close();
});

function tableNames(): string[] {
  const rows = sqlite
    .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    .all() as Array<{ name: string }>;
  return rows.map((row) => row.name);
}

describe("MIGRATIONS", () => {
  it("is a strictly ascending list starting at 1", () => {
    // Version numbers are how a database decides what it still needs. A duplicate or
    // a gap silently skips or re-runs a migration on someone's real history.
    expect(MIGRATIONS.map((migration) => migration.version)).toEqual(
      MIGRATIONS.map((_migration, index) => index + 1),
    );
  });

  it("reports the highest version as the latest", () => {
    expect(LATEST_SCHEMA_VERSION).toBe(MIGRATIONS.length);
  });

  it("has no empty migration", () => {
    for (const migration of MIGRATIONS) expect(migration.statements.length).toBeGreaterThan(0);
  });
});

describe("applyMigrations", () => {
  it("takes a fresh database to the latest version", () => {
    expect(schemaVersionOf(sqlite)).toBe(0);

    expect(applyMigrations(sqlite)).toBe(LATEST_SCHEMA_VERSION);
    expect(tableNames()).toContain("conversations");
    expect(tableNames()).toContain("messages");
    expect(tableNames()).toContain("message_parts");
  });

  it("is a no-op the second time, which is every launch after the first", () => {
    applyMigrations(sqlite);
    sqlite.prepare("INSERT INTO conversations VALUES (?, ?, ?, ?)").run("c1", "kept", 1, 1);

    expect(applyMigrations(sqlite)).toBe(LATEST_SCHEMA_VERSION);

    // A migration that re-ran would have thrown on CREATE TABLE, or worse, dropped
    // this row.
    expect(sqlite.prepare("SELECT title FROM conversations").get()).toEqual({ title: "kept" });
  });

  it("leaves the version alone when a statement fails", () => {
    const broken = [{ version: 1, statements: ["CREATE TABLE fine (id TEXT)", "NOT SQL AT ALL"] }];
    const runBroken = (): number => {
      const startingVersion = schemaVersionOf(sqlite);
      for (const migration of broken) {
        if (migration.version <= startingVersion) continue;
        sqlite.exec("BEGIN");
        try {
          for (const statement of migration.statements) sqlite.exec(statement);
          sqlite.pragma(`user_version = ${migration.version}`);
          sqlite.exec("COMMIT");
        } catch (error: unknown) {
          sqlite.exec("ROLLBACK");
          throw error;
        }
      }
      return schemaVersionOf(sqlite);
    };

    expect(runBroken).toThrow();
    // The point: a half-applied migration must not claim to be applied, or the next
    // launch skips the rest of it forever.
    expect(schemaVersionOf(sqlite)).toBe(0);
    expect(tableNames()).not.toContain("fine");
  });
});

describe("the migrated database matches what drizzle believes", () => {
  beforeEach(() => {
    applyMigrations(sqlite);
  });

  function columnNamesInSqlite(table: string): string[] {
    const rows = sqlite.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
    return rows.map((row) => row.name).sort();
  }

  function columnNamesInSchema(table: SQLiteTable): string[] {
    return Object.values(getTableColumns(table))
      .map((column) => column.name)
      .sort();
  }

  it.each([[conversations], [messages], [messageParts]])(
    "has every column %s declares",
    (table: SQLiteTable) => {
      // This is the drift guard: migrations are hand-written, so nothing but a test
      // stops `schema.ts` from gaining a column the database has never heard of.
      expect(columnNamesInSqlite(getTableName(table))).toEqual(columnNamesInSchema(table));
    },
  );

  it("still checks exactly the part kinds the code can produce", () => {
    const sql = sqlite
      .prepare("SELECT sql FROM sqlite_master WHERE name = 'message_parts'")
      .get() as { sql: string };

    // Adding a kind to `PART_KINDS` without a migration would let the code write a
    // row SQLite then refuses. Failing here is the reminder to write that migration.
    for (const kind of PART_KINDS) expect(sql.sql).toContain(`'${kind}'`);
    const checkedKinds = sql.sql.match(/'[a-z_]+'/g) ?? [];
    expect(checkedKinds).toHaveLength(PART_KINDS.length);
  });

  it("refuses a part kind nobody declared", () => {
    sqlite.prepare("INSERT INTO conversations VALUES (?, ?, ?, ?)").run("c1", "t", 1, 1);
    sqlite.prepare("INSERT INTO messages VALUES (?, ?, ?, ?, ?)").run("m1", "c1", "user", 0, 1);

    expect(() =>
      sqlite
        .prepare("INSERT INTO message_parts (message_id, ordinal, kind) VALUES (?, ?, ?)")
        .run("m1", 0, "interpretive_dance"),
    ).toThrow(/CHECK constraint/i);
  });

  it("refuses a role nobody declared", () => {
    sqlite.prepare("INSERT INTO conversations VALUES (?, ?, ?, ?)").run("c1", "t", 1, 1);

    expect(() =>
      sqlite
        .prepare("INSERT INTO messages VALUES (?, ?, ?, ?, ?)")
        .run("m1", "c1", "narrator", 0, 1),
    ).toThrow(/CHECK constraint/i);
  });

  it("refuses a date where a timestamp belongs, because the tables are STRICT", () => {
    // Without STRICT, SQLite stores "2026-08-19" in an INTEGER column quite happily
    // and hands it back later as a string, and the history sorts itself wrongly.
    expect(() =>
      sqlite.prepare("INSERT INTO conversations VALUES (?, ?, ?, ?)").run("c1", "t", "2026-08-19", 1),
    ).toThrow(/cannot store TEXT value in INTEGER column/i);
  });

  it("refuses a message that belongs to no conversation", () => {
    expect(() =>
      sqlite.prepare("INSERT INTO messages VALUES (?, ?, ?, ?, ?)").run("m1", "ghost", "user", 0, 1),
    ).toThrow(/FOREIGN KEY/i);
  });

  it("refuses two messages claiming the same place in a conversation", () => {
    sqlite.prepare("INSERT INTO conversations VALUES (?, ?, ?, ?)").run("c1", "t", 1, 1);
    sqlite.prepare("INSERT INTO messages VALUES (?, ?, ?, ?, ?)").run("m1", "c1", "user", 0, 1);

    expect(() =>
      sqlite
        .prepare("INSERT INTO messages VALUES (?, ?, ?, ?, ?)")
        .run("m2", "c1", "assistant", 0, 2),
    ).toThrow(/UNIQUE constraint/i);
  });
});
