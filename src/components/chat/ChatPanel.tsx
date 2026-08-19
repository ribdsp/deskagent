import { useAtomValue } from "jotai";
import { History, Plus } from "lucide-react";
import { useState } from "react";
import { cn } from "../../lib/cn";
import {
  hasBridgeAtom,
  readyAtom,
  useChatBridge,
  useChatView,
  useConversations,
} from "../../renderer/atoms";
import { isAnsweringHere } from "../../renderer/chat_state";
import { HidePanelButton } from "../ui/HidePanelButton";
import { Composer } from "./Composer";
import { HistorySheet } from "./HistorySheet";
import { MessageList } from "./MessageList";

/**
 * The whole panel.
 *
 * Everything that talks to the main process is gathered here, so the pieces below draw what
 * they are handed and nothing else. The state they draw from lives in the main process:
 * this component can be unmounted and rebuilt -- which is what closing and reopening the
 * window does -- and the answer keeps arriving regardless.
 */

export function ChatPanel() {
  const actions = useChatBridge();
  const view = useChatView();
  const conversations = useConversations();
  const hasBridge = useAtomValue(hasBridgeAtom);
  const isReady = useAtomValue(readyAtom);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);

  if (!hasBridge) return <Unbridged />;

  const isAnswering = isAnsweringHere(view);
  const isBusy = view.status === "streaming";

  return (
    <div className="relative flex h-full flex-col overflow-hidden border-l border-line bg-panel">
      <header className="flex h-9 shrink-0 items-center gap-2 border-b border-line px-3">
        <span
          aria-hidden="true"
          className={cn(
            "size-1.5 shrink-0 rounded-full",
            isBusy ? "animate-pulse bg-active" : "bg-signal",
          )}
        />
        <span className="min-w-0 flex-1 truncate text-[12px] text-ink-dim">
          {view.conversation?.title ?? "New conversation"}
        </span>

        {isBusy && !isAnswering ? (
          <span
            title="A turn is running in another conversation"
            className="shrink-0 font-mono text-[10px] tracking-[0.06em] text-active uppercase"
          >
            elsewhere
          </span>
        ) : null}

        <button
          type="button"
          onClick={() => void actions.open(null)}
          aria-label="New conversation"
          title="New conversation"
          className="grid size-6 shrink-0 place-items-center rounded text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          <Plus aria-hidden="true" className="size-3.5" strokeWidth={1.75} />
        </button>
        <button
          type="button"
          onClick={() => setIsHistoryOpen(true)}
          aria-label="History"
          title="History"
          className="grid size-6 shrink-0 place-items-center rounded text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none"
        >
          <History aria-hidden="true" className="size-3.5" strokeWidth={1.75} />
        </button>
        <HidePanelButton />
      </header>

      {view.notice === null ? null : (
        <button
          type="button"
          onClick={actions.dismissNotice}
          title="Dismiss"
          className="shrink-0 border-b border-danger/40 bg-danger/10 px-3 py-1.5 text-left text-[12px] text-ink-dim transition-colors hover:bg-danger/15 focus-visible:ring-1 focus-visible:ring-danger focus-visible:outline-none"
        >
          {view.notice}
        </button>
      )}

      {isReady ? (
        <MessageList
          messages={view.messages}
          reasoning={view.reasoning}
          text={view.text}
          isAnswering={isAnswering}
        />
      ) : (
        <div className="flex-1 px-3 py-6 font-mono text-[10px] tracking-[0.08em] text-muted uppercase">
          restoring
        </div>
      )}

      <Composer
        isAnswering={isAnswering}
        isBusy={isBusy}
        onSend={(input) => actions.send({ ...input, conversationId: view.conversation?.id })}
        onCancel={actions.cancel}
      />

      {isHistoryOpen ? (
        <HistorySheet
          conversations={conversations}
          currentId={view.conversation?.id ?? null}
          onOpen={(conversationId) => {
            setIsHistoryOpen(false);
            void actions.open(conversationId);
          }}
          onRename={(conversationId, title) => void actions.rename(conversationId, title)}
          onRemove={(conversationId) => void actions.remove(conversationId)}
          onClose={() => setIsHistoryOpen(false)}
        />
      ) : null}
    </div>
  );
}

/**
 * No preload bridge.
 *
 * Nothing works in this state -- there is no channel to the main process at all -- so the
 * panel says that plainly instead of showing a composer that silently swallows questions.
 */
function Unbridged() {
  return (
    <div className="flex h-full flex-col items-start gap-1.5 border-l border-line bg-panel p-4">
      <span className="font-mono text-[10px] tracking-[0.08em] text-danger uppercase">
        no bridge
      </span>
      <p className="text-ink-dim">
        The preload script did not load, so this window cannot reach the app. Quit from the
        notification area and start it again.
      </p>
    </div>
  );
}
