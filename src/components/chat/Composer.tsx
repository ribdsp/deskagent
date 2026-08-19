import { ArrowUp, ImagePlus, Square, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ChatSendInput } from "../../bridge";
import { cn } from "../../lib/cn";
import { type Attachment, readAttachment, removeAttachment, triageFiles } from "../../renderer/images";

/**
 * Where a question is written.
 *
 * The box grows with what you type and stops at six lines or so, because past that the
 * transcript is what should be on screen, not the thing you are writing into it. Enter
 * sends, Shift+Enter breaks the line -- the reverse would make a paragraph impossible in a
 * panel this size.
 *
 * A refused question keeps its text. The composer only empties once the main process has
 * accepted it, so a send that lost a race does not also lose what you wrote.
 */

/** Roughly six lines. */
const MAX_INPUT_PX = 168;

let sequence = 0;

/** Local to this window and this session -- an attachment id never leaves the renderer. */
function newAttachmentId(): string {
  sequence += 1;
  return `att-${sequence}`;
}

interface ComposerProps {
  /** True while the running turn is answering the conversation on screen. */
  readonly isAnswering: boolean;
  /** True while a turn is running at all, here or in another conversation. */
  readonly isBusy: boolean;
  /** Resolves false when the question was refused, which keeps the draft. */
  readonly onSend: (input: ChatSendInput) => Promise<boolean>;
  readonly onCancel: () => void;
}

export function Composer({ isAnswering, isBusy, onSend, onCancel }: ComposerProps) {
  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<readonly Attachment[]>([]);
  const [notes, setNotes] = useState<readonly string[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const box = input.current;
    if (!box) return;
    // Measured, not calculated: line height, wrapping and the font are all the browser's
    // business, and `scrollHeight` is the one number that already knows about them.
    box.style.height = "auto";
    box.style.height = `${Math.min(box.scrollHeight, MAX_INPUT_PX)}px`;
  }, [draft]);

  const takeFiles = async (files: readonly File[]) => {
    if (files.length === 0) return;
    const { accepted, rejected } = triageFiles(attachments, files);
    const unreadable: string[] = [];
    // A read can fail on its own -- a file that moved between the drop and the read, or a
    // permission the browser will not explain. That is one picture's problem, not the
    // drop's, so the rest still go through and this one says so.
    const read = await Promise.all(
      accepted.map((file) =>
        readAttachment(file, newAttachmentId()).catch(() => {
          unreadable.push(`${file.name} could not be read.`);
          return null;
        }),
      ),
    );
    setAttachments((was) => [...was, ...read.filter((one): one is Attachment => one !== null)]);
    setNotes([...rejected, ...unreadable]);
  };

  const handlePaste = (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const files = Array.from(event.clipboardData.files);
    if (files.length === 0) return;
    // Only when there is something to take: a paste carrying both an image and its text
    // should still put the text in the box.
    event.preventDefault();
    void takeFiles(files);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    void takeFiles(Array.from(event.dataTransfer.files));
  };

  const canSend = !isBusy && !isSending && (draft.trim() !== "" || attachments.length > 0);

  const handleSend = async () => {
    if (!canSend) return;
    setIsSending(true);
    try {
      const sent = await onSend({
        text: draft.trim(),
        images: attachments.map((one) => one.dataUrl),
      });
      if (!sent) return;
      setDraft("");
      setAttachments([]);
      setNotes([]);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    event.preventDefault();
    void handleSend();
  };

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={cn(
        "border-t bg-panel px-3 pt-2 pb-3 transition-colors",
        isDragging ? "border-signal bg-raised" : "border-line",
      )}
    >
      {notes.length > 0 ? (
        <div className="mb-2 flex items-start gap-1.5 rounded border border-signal-dim bg-raised px-2 py-1.5">
          <div className="flex-1 space-y-0.5 text-[11px] leading-[1.45] text-ink-dim">
            {notes.map((note) => (
              <p key={note}>{note}</p>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setNotes([])}
            aria-label="Dismiss"
            className="mt-px grid size-4 place-items-center rounded text-muted hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
          >
            <X aria-hidden="true" className="size-3" strokeWidth={1.75} />
          </button>
        </div>
      ) : null}

      {attachments.length > 0 ? (
        <div className="mb-2 flex flex-wrap gap-1.5">
          {attachments.map((one) => (
            <div key={one.id} className="group relative">
              <img
                src={one.dataUrl}
                alt={one.name}
                className="size-12 rounded border border-line object-cover"
              />
              <button
                type="button"
                onClick={() => setAttachments((was) => removeAttachment(was, one.id))}
                aria-label={`Remove ${one.name}`}
                className="absolute -top-1 -right-1 grid size-4 place-items-center rounded-full border border-line bg-panel text-muted opacity-0 transition-opacity group-hover:opacity-100 hover:text-danger focus-visible:opacity-100 focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
              >
                <X aria-hidden="true" className="size-2.5" strokeWidth={2} />
              </button>
            </div>
          ))}
        </div>
      ) : null}

      <div className="flex items-end gap-1.5">
        <textarea
          ref={input}
          value={draft}
          rows={1}
          // Focused on mount: this window opens in order to be typed into, and the panel
          // holds nothing else that could reasonably want the caret.
          autoFocus
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
          placeholder={isBusy && !isAnswering ? "Answering elsewhere…" : "Ask anything"}
          aria-label="Message"
          className="min-h-8 flex-1 resize-none rounded border border-line bg-sunken px-2 py-1.5 leading-[1.5] text-ink placeholder:text-muted focus:border-line-strong focus-visible:outline-none"
        />

        {isAnswering ? (
          <button
            type="button"
            onClick={onCancel}
            aria-label="Stop"
            title="Stop"
            className="grid size-8 shrink-0 place-items-center rounded border border-line bg-raised text-ink-dim transition-colors hover:border-line-strong hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
          >
            <Square aria-hidden="true" className="size-3 fill-current" strokeWidth={0} />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => void handleSend()}
            disabled={!canSend}
            aria-label="Send"
            className="grid size-8 shrink-0 place-items-center rounded bg-signal text-sunken transition-opacity hover:opacity-90 focus-visible:ring-1 focus-visible:ring-signal focus-visible:ring-offset-1 focus-visible:ring-offset-panel focus-visible:outline-none disabled:cursor-not-allowed disabled:bg-raised disabled:text-muted"
          >
            <ArrowUp aria-hidden="true" className="size-4" strokeWidth={2} />
          </button>
        )}
      </div>

      <div className="mt-1 flex items-center gap-1 font-mono text-[10px] tracking-[0.06em] text-muted">
        <ImagePlus aria-hidden="true" className="size-2.5" strokeWidth={1.75} />
        <span>paste or drop an image</span>
      </div>
    </div>
  );
}
