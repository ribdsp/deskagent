import { useEffect, useRef } from "react";
import type { ChatMessage } from "../../bridge";
import { Markdown } from "./Markdown";
import { MessageRow } from "./MessageRow";
import { ReasoningTrace } from "./ReasoningTrace";

/**
 * The transcript, with whatever is arriving right now at the end of it.
 *
 * The tail is drawn from the two live strings rather than from a message, because there is
 * no message yet -- it is written down once the turn ends, and at that moment the tail is
 * replaced by the stored version of the same words. That swap is invisible when it works
 * and self-correcting when it does not.
 *
 * Autoscroll follows the bottom only while you are already there. Scrolling up to read
 * something is a decision, and yanking the view back down mid-sentence would undo it.
 */

/** How far from the bottom still counts as "at the bottom". */
const STICK_SLACK = 64;

interface MessageListProps {
  readonly messages: readonly ChatMessage[];
  /** The live tail. Both empty until the first delta lands. */
  readonly reasoning: string;
  readonly text: string;
  /** True while the running turn is the one answering this conversation. */
  readonly isAnswering: boolean;
}

export function MessageList({ messages, reasoning, text, isAnswering }: MessageListProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    const box = scroller.current;
    if (box && stick.current) box.scrollTop = box.scrollHeight;
  }, [messages, reasoning, text, isAnswering]);

  const handleScroll = () => {
    const box = scroller.current;
    if (box) {
      stick.current = box.scrollHeight - box.scrollTop - box.clientHeight < STICK_SLACK;
    }
  };

  const isEmpty = messages.length === 0 && !isAnswering;

  return (
    <div
      ref={scroller}
      onScroll={handleScroll}
      className="flex-1 overflow-y-auto overscroll-contain px-3 py-2"
    >
      {isEmpty ? <Blank /> : null}

      {messages.map((message) => (
        <MessageRow key={message.id} message={message} />
      ))}

      {isAnswering ? (
        <div className="my-2.5">
          <ReasoningTrace text={reasoning} live />
          {text === "" ? null : <Markdown>{text}</Markdown>}
          {text === "" && reasoning === "" ? <Waiting /> : null}
        </div>
      ) : null}
    </div>
  );
}

/**
 * Before the first delta.
 *
 * Something has to move, or a slow first token reads as a dead panel -- but a spinner over
 * a whole column would be louder than the answer that replaces it.
 */
function Waiting() {
  return (
    <div className="flex items-center gap-1.5 py-0.5">
      <span aria-hidden="true" className="size-1.5 animate-pulse rounded-full bg-active" />
      <span className="font-mono text-[10px] tracking-[0.08em] text-muted uppercase">working</span>
    </div>
  );
}

/**
 * An empty conversation.
 *
 * No hero, no suggestion chips. This panel sits over whatever you were already doing, and
 * a greeting the size of the window would be in the way of the reason you opened it.
 */
function Blank() {
  return (
    <div className="px-0.5 py-6">
      <div className="font-mono text-[10px] tracking-[0.08em] text-muted uppercase">deskagent</div>
      <p className="mt-1.5 text-ink-dim">Ask something, or paste an image.</p>
    </div>
  );
}
