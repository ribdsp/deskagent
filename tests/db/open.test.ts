import { existsSync, mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { IN_MEMORY, LATEST_SCHEMA_VERSION, type OpenedDatabase, openDatabase } from "@/db/open";
import { conversations } from "@/db/schema";

let dir: string;
const opened: OpenedDatabase[] = [];

function open(filePath: string): OpenedDatabase {
  const database = openDatabase(filePath);
  opened.push(database);
  return database;
}

beforeEach(() => {
  dir = mkdtempSync(path.join(os.tmpdir(), "deskagent-db-"));
});

afterEach(() => {
  for (const database of opened.splice(0)) {
    try {
      database.close();
    } catch {
      // Already closed by the test itself; nothing to clean up.
    }
  }
  rmSync(dir, { recursive: true, force: true });
});

describe("openDatabase", () => {
  it("creates the directory the file lives in", () => {
    // First launch has no %APPDATA%\deskagent, and SQLite does not create one -- it
    // fails with SQLITE_CANTOPEN, which reads like a corrupt install.
    const nested = path.join(dir, "does", "not", "exist", "history.sqlite");

    const database = open(nested);

    expect(existsSync(nested)).toBe(true);
    expect(database.filePath).toBe(nested);
  });

  it("migrates a brand new file to the latest schema", () => {
    const database = open(path.join(dir, "history.sqlite"));

    expect(database.schemaVersion).toBe(LATEST_SCHEMA_VERSION);
  });

  it("reopens an existing file without touching what is in it", () => {
    const filePath = path.join(dir, "history.sqlite");
    const first = open(filePath);
    first.db
      .insert(conversations)
      .values({ id: "c1", title: "survives", createdAt: new Date(1), updatedAt: new Date(1) })
      .run();
    first.close();

    const second = open(filePath);

    expect(second.schemaVersion).toBe(LATEST_SCHEMA_VERSION);
    expect(second.db.select().from(conversations).all()).toHaveLength(1);
  });

  it("enforces cascades, which SQLite ignores unless asked per connection", () => {
    const database = open(path.join(dir, "history.sqlite"));

    expect(database.sqlite.pragma("foreign_keys", { simple: true })).toBe(1);
  });

  it("uses WAL on disk, so reading history does not block a streaming turn", () => {
    const database = open(path.join(dir, "history.sqlite"));

    expect(database.sqlite.pragma("journal_mode", { simple: true })).toBe("wal");
    expect(database.sqlite.pragma("busy_timeout", { simple: true })).toBe(5000);
  });

  it("keeps an in-memory database off the filesystem entirely", () => {
    const database = open(IN_MEMORY);

    expect(database.schemaVersion).toBe(LATEST_SCHEMA_VERSION);
    // `:memory:` cannot do WAL; asking for it would leave the pragma at its default.
    expect(database.sqlite.pragma("journal_mode", { simple: true })).toBe("memory");
    expect(existsSync(path.join(process.cwd(), IN_MEMORY))).toBe(false);
  });

  it("closes cleanly, leaving no write-ahead log for the next launch to replay", () => {
    const filePath = path.join(dir, "history.sqlite");
    const database = open(filePath);
    database.db
      .insert(conversations)
      .values({ id: "c1", title: "t", createdAt: new Date(1), updatedAt: new Date(1) })
      .run();

    database.close();

    expect(existsSync(filePath)).toBe(true);
    expect(existsSync(`${filePath}-wal`)).toBe(false);
  });

  it("does not leave a handle open on a database it refused", () => {
    // A directory is not a database. What matters is that the failure arrives as an
    // error instead of a half-open handle keeping the path locked on Windows.
    expect(() => openDatabase(path.join(dir, "a-directory", ".."))).toThrow();
  });
});
