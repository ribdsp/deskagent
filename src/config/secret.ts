/**
 * A string that does not print itself.
 *
 * The API key is the one value in this app whose accidental disclosure is
 * irreversible, and the ways it escapes are all boring: a `console.log` of the
 * config object, a `JSON.stringify` into a log line, a template literal in an
 * error message, an IPC payload someone widened. So the key is never held as a
 * plain string outside the one call that needs it -- `reveal()` at the moment the
 * request is built -- and every path that turns a value into text is overridden to
 * yield a placeholder instead.
 *
 * This is not encryption. Anything running in the main process can call `reveal()`.
 * It is a guard against the accidents, which are the realistic threat.
 */

export const REDACTED = "[redacted]";

const NODE_INSPECT = Symbol.for("nodejs.util.inspect.custom");

export class Secret {
  readonly #value: string;

  constructor(value: string) {
    this.#value = value;
  }

  /** The only way out. Call it where the value is used, never to store a copy. */
  reveal(): string {
    return this.#value;
  }

  get isEmpty(): boolean {
    return this.#value.length === 0;
  }

  /**
   * Enough of the key to recognise which one is loaded, and not enough to use.
   * Short values are not hinted at all -- for a 12-character key a 4-character
   * prefix is most of it.
   */
  hint(): string {
    if (this.#value.length < 16) return REDACTED;
    return `${this.#value.slice(0, 6)}...${this.#value.slice(-4)}`;
  }

  toString(): string {
    return REDACTED;
  }

  toJSON(): string {
    return REDACTED;
  }

  /** `console.log` goes through util.inspect, which ignores toString(). */
  [NODE_INSPECT](): string {
    return `Secret(${REDACTED})`;
  }

  get [Symbol.toStringTag](): string {
    return "Secret";
  }
}

/** Template literals call this before toString(), so it has to be covered too. */
Object.defineProperty(Secret.prototype, Symbol.toPrimitive, {
  value: () => REDACTED,
  enumerable: false,
});
