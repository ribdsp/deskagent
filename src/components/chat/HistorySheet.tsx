import { Check, Pencil, Plus, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { ChatConversation } from "../../bridge";
import { cn } from "../../lib/cn";
import { relativeTime } from "../../lib/time";

/**
 * Every conversation, over the top of the current one.
 *
 * A sheet rather than a sidebar: at this width a permanent list would leave the transcript
 * about 240px, and the list is something you visit rather than something you watch.
 *
 * Deleting takes two clicks in the same row. A conversation is the only thing in this app
 * that cannot be recovered, and a modal for it would be both louder and easier to dismiss
 * by reflex than a button that changes what it says.
 */

interface HistorySheetProps {
  readonly conversations: readonly ChatConversation[];
  /** Which one is on screen behind the sheet, if any. */
  readonly currentId: string | null;
  /** Null opens a blank panel for a new conversation. */
  readonly onOpen: (conversationId: string | null) => void;
  readonly onRename: (conversationId: string, title: string) => void;
  readonly onRemove: (conversationId: string) => void;
  readonly onClose: () => void;
}

export function HistorySheet({
  conversations,
  currentId,
  onOpen,
  onRename,
  onRemove,
  onClose,
}: HistorySheetProps) {
  const [confirming, setConfirming] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);

  useEffect(() => {
    // Escape belongs to whatever is on top, and while this is open that is the sheet.
    const handle = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [onClose]);

  return (
    <div className="absolute inset-0 z-10 flex flex-col bg-panel">
      <header className="flex h-9 shrink-0 items-center justify-between border-b border-line px-3">
        <span className="font-mono text-[10px] tracking-[0.08em] text-muted uppercase">history</span>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close history"
          className="grid size-6 place-items-center rounded text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          <X aria-hidden="true" className="size-3.5" strokeWidth={1.75} />
        </button>
      </header>

      <div className="flex-1 overflow-y-auto overscroll-contain p-2">
        <button
          type="button"
          onClick={() => onOpen(null)}
          className="mb-2 flex w-full items-center gap-1.5 rounded border border-line px-2 py-1.5 text-left text-ink-dim transition-colors hover:border-line-strong hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          <Plus aria-hidden="true" className="size-3.5 text-signal" strokeWidth={1.75} />
          <span>New conversation</span>
        </button>

        {conversations.length === 0 ? (
          <p className="px-2 py-4 text-[12px] text-muted">Nothing here yet.</p>
        ) : null}

        <ul className="space-y-px">
          {conversations.map((one) => (
            <li key={one.id}>
              <Row
                conversation={one}
                isCurrent={one.id === currentId}
                isEditing={editing === one.id}
                isConfirming={confirming === one.id}
                onOpen={() => onOpen(one.id)}
                onEdit={() => {
                  setConfirming(null);
                  setEditing(one.id);
                }}
                onRename={(title) => {
                  setEditing(null);
                  if (title !== "" && title !== one.title) onRename(one.id, title);
                }}
                onAskRemove={() => {
                  setEditing(null);
                  setConfirming(one.id);
                }}
                onCancelRemove={() => setConfirming(null)}
                onRemove={() => {
                  setConfirming(null);
                  onRemove(one.id);
                }}
              />
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

interface RowProps {
  readonly conversation: ChatConversation;
  readonly isCurrent: boolean;
  readonly isEditing: boolean;
  readonly isConfirming: boolean;
  readonly onOpen: () => void;
  readonly onEdit: () => void;
  /** An empty title, or the one it already had, is treated as a cancel. */
  readonly onRename: (title: string) => void;
  readonly onAskRemove: () => void;
  readonly onCancelRemove: () => void;
  readonly onRemove: () => void;
}

function Row({
  conversation,
  isCurrent,
  isEditing,
  isConfirming,
  onOpen,
  onEdit,
  onRename,
  onAskRemove,
  onCancelRemove,
  onRemove,
}: RowProps) {
  if (isEditing) return <TitleInput title={conversation.title} onDone={onRename} />;

  if (isConfirming) {
    return (
      <div className="flex items-center gap-1.5 rounded border border-danger/60 bg-raised px-2 py-1.5">
        <span className="flex-1 truncate text-[12px] text-ink-dim">Delete for good?</span>
        <button
          type="button"
          onClick={onRemove}
          className="rounded px-1.5 py-0.5 font-mono text-[10px] tracking-[0.06em] text-danger uppercase transition-colors hover:bg-danger/15 focus-visible:ring-1 focus-visible:ring-danger focus-visible:outline-none"
        >
          delete
        </button>
        <button
          type="button"
          onClick={onCancelRemove}
          className="rounded px-1.5 py-0.5 font-mono text-[10px] tracking-[0.06em] text-muted uppercase transition-colors hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          keep
        </button>
      </div>
    );
  }

  return (
    <div
      className={cn(
        "group flex items-center gap-1 rounded pr-1 transition-colors hover:bg-raised",
        isCurrent && "bg-raised",
      )}
    >
      <button
        type="button"
        onClick={onOpen}
        className="flex min-w-0 flex-1 items-baseline gap-2 rounded px-2 py-1.5 text-left focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
      >
        <span
          className={cn(
            "min-w-0 flex-1 truncate text-[12px]",
            isCurrent ? "text-ink" : "text-ink-dim",
          )}
        >
          {conversation.title}
        </span>
        <span className="shrink-0 font-mono text-[10px] text-muted">
          {relativeTime(conversation.updatedAt)}
        </span>
      </button>

      <button
        type="button"
        onClick={onEdit}
        aria-label={`Rename ${conversation.title}`}
        className="grid size-5 shrink-0 place-items-center rounded text-muted opacity-0 transition-opacity group-hover:opacity-100 hover:text-ink focus-visible:opacity-100 focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
      >
        <Pencil aria-hidden="true" className="size-3" strokeWidth={1.75} />
      </button>
      <button
        type="button"
        onClick={onAskRemove}
        aria-label={`Delete ${conversation.title}`}
        className="grid size-5 shrink-0 place-items-center rounded text-muted opacity-0 transition-opacity group-hover:opacity-100 hover:text-danger focus-visible:opacity-100 focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
      >
        <Trash2 aria-hidden="true" className="size-3" strokeWidth={1.75} />
      </button>
    </div>
  );
}

function TitleInput({
  title,
  onDone,
}: {
  readonly title: string;
  readonly onDone: (title: string) => void;
}) {
  const [draft, setDraft] = useState(title);

  return (
    <div className="flex items-center gap-1 rounded border border-line-strong bg-raised pr-1">
      <input
        value={draft}
        // Opened by a click on this exact row, so the caret belongs here.
        autoFocus
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") onDone(draft.trim());
          if (event.key === "Escape") {
            // Stops the sheet's own Escape handler: the first one cancels the rename, not
            // the whole sheet.
            event.stopPropagation();
            onDone("");
          }
        }}
        // Clicking anywhere else commits, which is what a single-field edit should do.
        onBlur={() => onDone(draft.trim())}
        aria-label="Conversation title"
        className="min-w-0 flex-1 bg-transparent px-2 py-1.5 text-[12px] text-ink focus-visible:outline-none"
      />
      <button
        type="button"
        onClick={() => onDone(draft.trim())}
        aria-label="Save title"
        className="grid size-5 shrink-0 place-items-center rounded text-muted hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
      >
        <Check aria-hidden="true" className="size-3" strokeWidth={2} />
      </button>
    </div>
  );
}
