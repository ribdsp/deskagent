import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

/**
 * The repository is public. The gateway this developer actually uses is not.
 *
 * This suite is the guard: it walks every file that would be committed and fails if
 * the private gateway's name appears in any of them. It runs in CI, so the check
 * happens before a push rather than after one.
 *
 * The name is assembled from pieces on purpose -- a scanner that contains its own
 * needle would trip on itself, and this file is committed too.
 */

const PRIVATE_NAME = ["rin", "dri"].join("");
const REPO_ROOT = path.join(__dirname, "..", "..");

/**
 * Directories the walk does not enter: build output, dependencies, and local state.
 * Everything here is covered by .gitignore, which the last test in this file proves.
 */
const SKIPPED_DIRECTORIES = new Set([
  ".git",
  ".vite",
  "coverage",
  "dist",
  "node_modules",
  "out",
  "playwright-report",
  "test-results",
]);

/**
 * Files that exist on a developer's machine, are meant to hold private values, and
 * are gitignored. A private profile legitimately names the private gateway; the
 * point is that it never reaches git, not that it never exists.
 */
const SKIPPED_FILES = (relativePath: string): boolean => {
  const asPosix = relativePath.split(path.sep).join("/");
  if (asPosix === ".env" || asPosix.startsWith(".env.")) return asPosix !== ".env.example";
  if (asPosix.startsWith("profiles/")) return asPosix !== "profiles/example.yaml";
  if (asPosix === "audit.jsonl") return true;
  return /\.(png|jpg|jpeg|ico|icns|gif|webp|woff2?|ttf|zip|exe|dll|node|sqlite|sqlite-journal)$/i.test(asPosix);
};

function walk(directory: string, relativeTo = REPO_ROOT): string[] {
  const found: string[] = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const absolute = path.join(directory, entry.name);
    const relative = path.relative(relativeTo, absolute);

    if (entry.isDirectory()) {
      if (SKIPPED_DIRECTORIES.has(entry.name)) continue;
      found.push(...walk(absolute, relativeTo));
      continue;
    }

    if (!entry.isFile() || SKIPPED_FILES(relative)) continue;
    found.push(relative);
  }
  return found;
}

const committedFiles = walk(REPO_ROOT);

describe("what would be committed", () => {
  it("finds files to scan at all, so a broken walk cannot pass silently", () => {
    // A typo in the skip list that excluded everything would otherwise be a green
    // test that checks nothing.
    expect(committedFiles.length).toBeGreaterThan(20);
    expect(committedFiles).toContain(path.join("src", "main.ts"));
    expect(committedFiles).toContain("README.md");
  });

  it("never names the private gateway", () => {
    const offenders = committedFiles.filter((relative) => {
      const text = readFileSync(path.join(REPO_ROOT, relative), "utf8");
      return text.toLowerCase().includes(PRIVATE_NAME);
    });

    expect(offenders).toEqual([]);
  });

  it("carries no value that looks like a provider key", () => {
    // Long unbroken tokens after a known key prefix. Test fixtures use short,
    // dash-separated stand-ins, which is why they do not match.
    const keyShape = /\b(sk|xai|gsk|pk)-[A-Za-z0-9]{24,}\b/;
    const offenders = committedFiles.filter((relative) =>
      keyShape.test(readFileSync(path.join(REPO_ROOT, relative), "utf8")),
    );

    expect(offenders).toEqual([]);
  });

  it("keeps .env and private profiles out of git in the first place", () => {
    // The two scans above skip these paths, so this is what makes skipping them safe.
    const gitignore = readFileSync(path.join(REPO_ROOT, ".gitignore"), "utf8");

    expect(gitignore).toContain(".env");
    expect(gitignore).toContain("profiles/*.yaml");
    expect(gitignore).toContain("!profiles/example.yaml");
    expect(gitignore).toContain("audit.jsonl");
  });

  it("ships an example profile that points at a public endpoint", () => {
    const example = readFileSync(path.join(REPO_ROOT, "profiles", "example.yaml"), "utf8");

    expect(example.toLowerCase()).not.toContain(PRIVATE_NAME);
    // No key field: the example must not teach anyone to put one in YAML.
    expect(example).not.toMatch(/^\s*apiKey\s*:/m);
  });

  it("keeps the statSync-visible size of scanned files sane, so the walk stays cheap", () => {
    const biggest = committedFiles
      .map((relative) => statSync(path.join(REPO_ROOT, relative)).size)
      .reduce((max, size) => Math.max(max, size), 0);

    // package-lock.json is the largest committed text file; anything far past it
    // means the walk has wandered into generated output.
    expect(biggest).toBeLessThan(5_000_000);
  });
});
