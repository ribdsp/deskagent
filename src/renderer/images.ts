/**
 * Getting an image into the composer.
 *
 * Pasting and dropping both land here. The decision of what is allowed is separated from
 * the reading, so nothing large is loaded into memory only to be refused, and so the
 * refusal can be a sentence on screen rather than a rejected `invoke` nobody catches.
 *
 * The limits mirror `src/ipc/contracts/chat.ts` on purpose. That contract is the backstop;
 * this is the part that explains itself.
 */

/** As many as ride along with one question. Mirrors the contract's `IMAGE_LIMIT`. */
export const MAX_IMAGES = 8;

/** The contract's cap on a data URL, which is what actually crosses IPC. */
const MAX_DATA_URL_BYTES = 8_000_000;

/**
 * The largest file worth reading, derived from the cap above.
 *
 * base64 costs a third on top, so the check has to happen in source bytes -- measuring
 * after the read would mean discovering the problem with the whole thing already in
 * memory.
 */
export const MAX_SOURCE_BYTES = Math.floor((MAX_DATA_URL_BYTES / 4) * 3);

/**
 * What the provider is known to accept.
 *
 * A list rather than a `image/*` test: the gateway decodes these, and an unexpected
 * `image/heic` fails deep in the request instead of here.
 */
const SUPPORTED = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);

/** An image sitting in the composer, waiting to be sent. */
export interface Attachment {
  /** Stable for the life of the row: a React key, and what removal names. */
  readonly id: string;
  readonly name: string;
  /** Also the thumbnail's `src`, so nothing is read twice. */
  readonly dataUrl: string;
}

/** The part of a `File` this module needs, which is also the part a test can build. */
export interface FileLike {
  readonly name: string;
  readonly type: string;
  readonly size: number;
}

export interface Triage<T extends FileLike> {
  readonly accepted: readonly T[];
  /** Sentences to show as they are. One per problem, not one per batch. */
  readonly rejected: readonly string[];
}

/** For a file whose name the drop did not carry. */
const UNNAMED = "that image";

function describeSize(bytes: number): string {
  return `${Math.round(bytes / 100_000) / 10} MB`;
}

/**
 * Decides which files the composer will read, and what it says about the rest.
 *
 * Reports every problem in one pass: a mixed drop should be understandable at a glance
 * rather than one refusal at a time.
 */
export function triageFiles<T extends FileLike>(
  existing: readonly Attachment[],
  files: readonly T[],
): Triage<T> {
  const accepted: T[] = [];
  const rejected: string[] = [];
  let room = MAX_IMAGES - existing.length;
  let overflow = 0;

  for (const file of files) {
    const name = file.name === "" ? UNNAMED : file.name;

    if (!SUPPORTED.has(file.type)) {
      // Covers an empty type too: a drag source that told us nothing is not an invitation
      // to guess by extension.
      rejected.push(`${name} is not an image this can read -- PNG, JPEG, WebP or GIF.`);
      continue;
    }

    if (file.size > MAX_SOURCE_BYTES) {
      rejected.push(
        `${name} is ${describeSize(file.size)}, over the ${describeSize(MAX_SOURCE_BYTES)} limit for one image.`,
      );
      continue;
    }

    if (room <= 0) {
      overflow += 1;
      continue;
    }

    accepted.push(file);
    room -= 1;
  }

  if (overflow > 0) {
    // One sentence for the whole overflow: the reason is the same for every file in it.
    rejected.push(
      `${overflow} more ${overflow === 1 ? "image" : "images"} left out -- at most ${MAX_IMAGES} go with one question.`,
    );
  }

  return { accepted, rejected };
}

export function removeAttachment(
  attachments: readonly Attachment[],
  id: string,
): readonly Attachment[] {
  const remaining = attachments.filter((row) => row.id !== id);
  // Same array back when nothing matched, so a stray remove cannot cost a render.
  return remaining.length === attachments.length ? attachments : remaining;
}

/**
 * Reads one accepted file into an attachment.
 *
 * Kept apart from the deciding above, and deliberately thin: `FileReader` is the only
 * thing here that a test would have to fake.
 */
export function readAttachment(file: File, id: string): Promise<Attachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => {
      reject(new Error(`${file.name === "" ? UNNAMED : file.name} could not be read.`));
    };
    reader.onload = () => {
      const dataUrl = reader.result;
      if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:image/")) {
        reject(new Error(`${file.name === "" ? UNNAMED : file.name} did not read as an image.`));
        return;
      }
      resolve({ id, name: file.name === "" ? UNNAMED : file.name, dataUrl });
    };
    reader.readAsDataURL(file);
  });
}
