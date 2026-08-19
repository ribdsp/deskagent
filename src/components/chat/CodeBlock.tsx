import { Check, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { copyText } from "../../renderer/clipboard";
import { type CodeLine, highlight } from "../../renderer/highlight";

/**
 * A fenced code block.
 *
 * Highlighting is deliberately behind the text: the code is drawn plainly the moment it
 * arrives and gains colour once a grammar has loaded. During a stream that means an
 * answer's code is readable immediately instead of appearing a beat late, and a language
 * shiki does not carry simply stays plain forever, which is the correct outcome rather
 * than a failure.
 */

/**
 * How long the deltas have to stop before tokenising.
 *
 * A block arriving a word at a time would otherwise be re-tokenised on every delta --
 * hundreds of passes over a growing string, to produce colour nobody can read yet.
 */
const SETTLE_MS = 90;

/** How long the copy button admits it worked. */
const COPIED_MS = 1_200;

interface CodeBlockProps {
  readonly code: string;
  /** Whatever followed the fence. Empty when the model did not say.  */
  readonly label: string;
}

export function CodeBlock({ code, label }: CodeBlockProps) {
  const [lines, setLines] = useState<readonly CodeLine[] | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      void highlight(code, label).then((result) => {
        if (live) setLines(result);
      });
    }, SETTLE_MS);

    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [code, label]);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), COPIED_MS);
    return () => clearTimeout(timer);
  }, [copied]);

  const handleCopy = async () => {
    setCopied(await copyText(code));
  };

  return (
    <div className="my-2.5 overflow-hidden rounded border border-line bg-sunken">
      <div className="flex items-center justify-between border-b border-line/70 px-2.5 py-1">
        <span className="font-mono text-[10px] tracking-[0.08em] text-muted uppercase">
          {label === "" ? "code" : label}
        </span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          aria-label={copied ? "Copied" : "Copy code"}
          className="grid size-5 place-items-center rounded text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          {copied ? (
            <Check aria-hidden="true" className="size-3 text-active" strokeWidth={2} />
          ) : (
            <Copy aria-hidden="true" className="size-3" strokeWidth={1.75} />
          )}
        </button>
      </div>

      <pre className="overflow-x-auto px-2.5 py-2 font-mono text-[12px] leading-[1.6]">
        <code>
          {lines === null
            ? code
            : lines.map((tokens, index) => (
                // Positional and stateless: a line has no identity beyond where it is.
                <span key={index} className="block">
                  {tokens.length === 0
                    ? // Keeps a blank line one line tall inside a `pre`.
                      "​"
                    : tokens.map((token, tokenIndex) => (
                        <span
                          key={tokenIndex}
                          style={{
                            color: token.color,
                            fontStyle: token.italic ? "italic" : undefined,
                            fontWeight: token.bold ? 500 : undefined,
                          }}
                        >
                          {token.content}
                        </span>
                      ))}
                </span>
              ))}
        </code>
      </pre>
    </div>
  );
}
