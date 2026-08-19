import type { ChatMessage, ChatPart } from "../../bridge";
import { Markdown } from "./Markdown";
import { ReasoningTrace } from "./ReasoningTrace";

/**
 * One message in the transcript.
 *
 * There are no matched speech bubbles here. An answer is the reason the panel exists, so it
 * gets the full column width and the panel's own background; a question is context for it,
 * so it gets a raised block and an amber rule to mark who is speaking. At 380px wide,
 * indenting both sides would cost a fifth of the readable width to say something the
 * colour already says.
 *
 * Every part kind the schema allows is drawn, including the three no feature produces yet.
 * A part that falls through to nothing is data the model sent and the user never sees --
 * a placeholder that admits it cannot render something is strictly better than silence.
 */

/** How much of an unrenderable payload is worth showing. */
const SUMMARY_LIMIT = 200;

interface MessageRowProps {
  readonly message: ChatMessage;
}

export function MessageRow({ message }: MessageRowProps) {
  if (message.role === "user") {
    return (
      <div className="my-2.5 rounded-r border-l-2 border-signal bg-raised py-1.5 pr-2.5 pl-2.5">
        {message.parts.map((part) => (
          <PartView key={part.id} part={part} isQuestion />
        ))}
      </div>
    );
  }

  return (
    <div className="my-2.5">
      {message.role === "assistant" ? null : (
        // Neither role appears in a P1 transcript. If one ever does, it says which it is
        // rather than passing itself off as the assistant.
        <div className="mb-1 font-mono text-[10px] tracking-[0.08em] text-muted uppercase">
          {message.role}
        </div>
      )}
      {message.parts.map((part) => (
        <PartView key={part.id} part={part} />
      ))}
    </div>
  );
}

interface PartViewProps {
  readonly part: ChatPart;
  /** A question is shown as typed. Markdown is for what the model writes. */
  readonly isQuestion?: boolean;
}

function PartView({ part, isQuestion = false }: PartViewProps) {
  switch (part.kind) {
    case "text": {
      const text = part.text ?? "";
      if (text === "") return null;
      return isQuestion ? (
        <p className="whitespace-pre-wrap text-ink">{text}</p>
      ) : (
        <Markdown>{text}</Markdown>
      );
    }

    case "reasoning":
      return <ReasoningTrace text={part.text ?? ""} />;

    case "image":
      return <ImagePart payload={part.payload} />;

    case "error":
      return <ErrorPart text={part.text} />;

    case "tool_call":
    case "tool_result":
    case "citation":
      return <UnrenderedPart part={part} />;

    default:
      // A kind added to the schema before the panel learned to draw it. Nothing to show
      // is better than a crash that takes the whole transcript with it.
      return null;
  }
}

/**
 * A picture that rode along with a question.
 *
 * The source is a data URL the user themselves pasted, so drawing it fetches nothing and
 * tells nobody. A payload that does not look like one is reported rather than passed to
 * `src`, where a `javascript:` string would be a real problem.
 */
function ImagePart({ payload }: { readonly payload: unknown }) {
  const dataUrl = dataUrlOf(payload);
  if (dataUrl === null) {
    return (
      <div className="my-1.5 rounded border border-dashed border-line px-2 py-1 font-mono text-[10px] tracking-[0.06em] text-muted uppercase">
        image unavailable
      </div>
    );
  }

  return (
    <img
      src={dataUrl}
      alt="Attached image"
      className="my-1.5 max-h-48 rounded border border-line object-contain"
    />
  );
}

function dataUrlOf(payload: unknown): string | null {
  if (typeof payload !== "object" || payload === null || !("dataUrl" in payload)) return null;
  const { dataUrl } = payload as { dataUrl: unknown };
  return typeof dataUrl === "string" && dataUrl.startsWith("data:image/") ? dataUrl : null;
}

/**
 * A turn that ended badly.
 *
 * Stored as part of the answer rather than shown as a toast, because what went wrong is
 * part of what happened in the conversation and belongs where it happened.
 */
function ErrorPart({ text }: { readonly text: string | null }) {
  return (
    <div className="my-1.5 border-l-2 border-danger pl-2.5">
      <div className="font-mono text-[10px] tracking-[0.08em] text-danger uppercase">error</div>
      <p className="mt-0.5 whitespace-pre-wrap text-ink-dim">
        {text ?? "Something went wrong, and nothing was said about what."}
      </p>
    </div>
  );
}

/**
 * A part whose real card arrives with the feature that produces it.
 *
 * Tool calls, tool results and citations are P3. Until then this is deliberately plain and
 * quiet: enough to see that something happened and roughly what, without pretending to be
 * the interface it will eventually have.
 */
function UnrenderedPart({ part }: { readonly part: ChatPart }) {
  return (
    <div className="my-1.5 rounded border border-line/70 bg-sunken px-2 py-1">
      <div className="font-mono text-[10px] tracking-[0.08em] text-muted uppercase">
        {part.kind.replace("_", " ")}
      </div>
      <div className="mt-0.5 font-mono text-[11px] leading-[1.45] break-words text-ink-dim">
        {summarise(part)}
      </div>
    </div>
  );
}

function summarise(part: ChatPart): string {
  const raw = part.text ?? stringify(part.payload);
  return raw.length > SUMMARY_LIMIT ? `${raw.slice(0, SUMMARY_LIMIT)}…` : raw;
}

function stringify(payload: unknown): string {
  if (payload === null || payload === undefined) return "no detail";
  try {
    return JSON.stringify(payload) ?? String(payload);
  } catch {
    // Came from JSON.parse, so this should not happen -- but a placeholder is not worth
    // throwing over.
    return "unreadable detail";
  }
}
