import { ChevronRight } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { cn } from "../../lib/cn";

/**
 * The model's reasoning, kept subordinate to the answer.
 *
 * Open while it is arriving -- watching it think is the point of showing it at all -- and
 * closed again once the answer exists, because at that point the answer is what you came
 * for. An explicit click outlasts the stream; the auto-open does not fight it.
 *
 * Rendered as plain text rather than markdown on purpose. This is a trace, not a document,
 * and giving it headings and code blocks would let it compete with the answer below it.
 */

interface ReasoningTraceProps {
  readonly text: string;
  /** True while this trace is the one still being written. */
  readonly live?: boolean;
}

export function ReasoningTrace({ text, live = false }: ReasoningTraceProps) {
  const [open, setOpen] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);
  const shown = open || live;

  useEffect(() => {
    // Follows the tail while it grows, so the newest line is the visible one. Only while
    // live: yanking a trace someone opened to read would be rude.
    if (!live) return;
    const box = scroller.current;
    if (box) box.scrollTop = box.scrollHeight;
  }, [live, text]);

  if (text === "") return null;

  return (
    <div className={cn("my-1.5 border-l pl-2.5", live ? "border-active/60" : "border-line")}>
      <button
        type="button"
        onClick={() => setOpen((was) => !was)}
        aria-expanded={shown}
        className="group flex items-center gap-1 rounded font-mono text-[10px] tracking-[0.08em] uppercase focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
      >
        <ChevronRight
          aria-hidden="true"
          strokeWidth={1.75}
          className={cn(
            "size-2.5 transition-transform",
            shown ? "rotate-90 text-ink-dim" : "text-muted",
          )}
        />
        <span
          className={cn(
            "transition-colors group-hover:text-ink-dim",
            live ? "text-active" : "text-muted",
          )}
        >
          {live ? "thinking" : "reasoning"}
        </span>
      </button>

      {shown ? (
        <div
          ref={scroller}
          className="mt-1 max-h-40 overflow-y-auto pr-1 text-[12px] leading-[1.5] whitespace-pre-wrap text-muted"
        >
          {text}
        </div>
      ) : null}
    </div>
  );
}
