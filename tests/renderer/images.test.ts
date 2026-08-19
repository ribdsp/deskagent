import { describe, expect, it } from "vitest";
import {
  type Attachment,
  MAX_IMAGES,
  MAX_SOURCE_BYTES,
  removeAttachment,
  triageFiles,
} from "@/renderer/images";

/**
 * What the composer accepts when you paste or drop something.
 *
 * The IPC contract refuses a bad image too, but a rejected `invoke` is a thrown promise
 * with nothing useful to show. This layer decides first, in words, and only then is
 * anything read off disk.
 */

function file(name: string, type: string, size = 1_000): { name: string; type: string; size: number } {
  return { name, type, size };
}

function attachment(id: string): Attachment {
  return { id, name: `${id}.png`, dataUrl: "data:image/png;base64,aaaa" };
}

describe("triageFiles", () => {
  it("accepts the image formats the model can actually read", () => {
    const files = [
      file("shot.png", "image/png"),
      file("photo.jpg", "image/jpeg"),
      file("thing.webp", "image/webp"),
      file("loop.gif", "image/gif"),
    ];

    const { accepted, rejected } = triageFiles([], files);

    expect(accepted).toEqual(files);
    expect(rejected).toEqual([]);
  });

  it("refuses what is not an image, and names it", () => {
    const { accepted, rejected } = triageFiles([], [file("notes.pdf", "application/pdf")]);

    expect(accepted).toEqual([]);
    expect(rejected).toHaveLength(1);
    expect(rejected[0]).toContain("notes.pdf");
  });

  it("refuses a drop with no type at all rather than guessing", () => {
    // Some drag sources hand over an empty type. Reading it and hoping is how an
    // unsupported blob reaches the gateway as a data URL it cannot decode.
    const { accepted, rejected } = triageFiles([], [file("mystery", "")]);

    expect(accepted).toEqual([]);
    expect(rejected[0]).toContain("mystery");
  });

  it("refuses one too large to survive base64 and the IPC cap", () => {
    const { accepted, rejected } = triageFiles([], [file("huge.png", "image/png", MAX_SOURCE_BYTES + 1)]);

    expect(accepted).toEqual([]);
    expect(rejected[0]).toContain("huge.png");
  });

  it("keeps one exactly at the cap, because the limit is inclusive", () => {
    const edge = file("edge.png", "image/png", MAX_SOURCE_BYTES);

    expect(triageFiles([], [edge]).accepted).toEqual([edge]);
  });

  it("only takes what still fits beside what is already attached", () => {
    const existing = Array.from({ length: MAX_IMAGES - 1 }, (_, index) => attachment(`a${index}`));
    const incoming = [file("first.png", "image/png"), file("second.png", "image/png")];

    const { accepted, rejected } = triageFiles(existing, incoming);

    expect(accepted).toEqual([incoming[0]]);
    expect(rejected).toHaveLength(1);
    expect(rejected[0]).toContain(String(MAX_IMAGES));
  });

  it("takes nothing once the row is full", () => {
    const full = Array.from({ length: MAX_IMAGES }, (_, index) => attachment(`a${index}`));

    const { accepted, rejected } = triageFiles(full, [file("one.png", "image/png")]);

    expect(accepted).toEqual([]);
    expect(rejected).toHaveLength(1);
  });

  it("reports every problem in one pass instead of stopping at the first", () => {
    // The composer shows these together; failing one at a time would make a mixed drop
    // take four attempts to understand.
    const { accepted, rejected } = triageFiles([], [
      file("good.png", "image/png"),
      file("notes.pdf", "application/pdf"),
      file("huge.png", "image/png", MAX_SOURCE_BYTES + 1),
    ]);

    expect(accepted).toHaveLength(1);
    expect(rejected).toHaveLength(2);
  });

  it("says nothing about an empty drop", () => {
    expect(triageFiles([], [])).toEqual({ accepted: [], rejected: [] });
  });
});

describe("removeAttachment", () => {
  it("drops the one asked for and leaves the rest in order", () => {
    const rows = [attachment("a"), attachment("b"), attachment("c")];

    expect(removeAttachment(rows, "b").map((row) => row.id)).toEqual(["a", "c"]);
  });

  it("returns the same list when the id is not there", () => {
    const rows = [attachment("a")];

    expect(removeAttachment(rows, "missing")).toEqual(rows);
  });
});
