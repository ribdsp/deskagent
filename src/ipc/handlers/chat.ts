import { ipcMain } from "electron";
import type { TurnService } from "../../conversation/turn";
import {
  chatCancel,
  chatDelete,
  chatList,
  chatOpen,
  chatRename,
  chatSend,
  chatState,
  chatUpdate,
} from "../contracts/chat";
import { type PushTarget, guard, pushTo } from "../validate";

/**
 * Wires the turn service to the panel.
 *
 * The service is the thing that owns a turn; this only carries messages to and from it.
 * That separation is what makes "close the panel mid-answer" work: unsubscribing, or
 * losing the window entirely, cannot reach into a turn that is already running.
 */

export interface ChatPort {
  readonly service: TurnService;
  /**
   * Where updates are sent, looked up per update rather than held.
   *
   * A reloaded renderer is the same window with different `webContents`; a captured
   * reference would keep pushing deltas at the destroyed one.
   */
  readonly target: () => PushTarget | undefined;
}

/** Returns the unsubscribe for the update stream, for `will-quit` to call. */
export function registerChatHandlers(port: ChatPort): () => void {
  ipcMain.handle(
    chatSend.name,
    guard(chatSend, (request) => port.service.send(request)),
  );

  ipcMain.handle(
    chatCancel.name,
    guard(chatCancel, () => {
      port.service.cancel();
    }),
  );

  ipcMain.handle(
    chatState.name,
    guard(chatState, () => port.service.snapshot()),
  );

  ipcMain.handle(
    chatOpen.name,
    guard(chatOpen, (conversationId) => port.service.open(conversationId)),
  );

  ipcMain.handle(
    chatList.name,
    guard(chatList, (options) => port.service.list(options)),
  );

  ipcMain.handle(
    chatRename.name,
    guard(chatRename, ({ conversationId, title }) =>
      port.service.rename(conversationId, title),
    ),
  );

  ipcMain.handle(
    chatDelete.name,
    guard(chatDelete, (conversationId) => port.service.remove(conversationId)),
  );

  return port.service.subscribe((update) => {
    pushTo(port.target(), chatUpdate, update);
  });
}
