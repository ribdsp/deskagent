import { type IpcRendererEvent, contextBridge, ipcRenderer } from "electron";
import { CHANNELS } from "./ipc/channel_names";
import type { ChatConversation, ChatSendInput, ChatSnapshot, ChatUpdate } from "./bridge";

/**
 * The only bridge between the renderer and the rest of the app.
 *
 * Every channel added here gets a zod contract in src/ipc/contracts before it is
 * wired up: the renderer renders text a model wrote, so anything it can reach
 * has to assume that text is hostile.
 */
contextBridge.exposeInMainWorld("deskagent", {
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
  },
  panel: {
    // Hides, never quits -- the session outlives the window. There is no quit
    // channel to expose.
    hide: (): Promise<void> => ipcRenderer.invoke(CHANNELS.panelHide) as Promise<void>,
  },
  chat: {
    // Resolves when the question is stored and the stream is running, not when the
    // answer is done. Everything after that arrives through onUpdate.
    send: (input: ChatSendInput): Promise<string> =>
      ipcRenderer.invoke(CHANNELS.chatSend, input) as Promise<string>,
    cancel: (): Promise<void> => ipcRenderer.invoke(CHANNELS.chatCancel) as Promise<void>,
    state: (): Promise<ChatSnapshot> =>
      ipcRenderer.invoke(CHANNELS.chatState) as Promise<ChatSnapshot>,
    open: (conversationId: string | null): Promise<ChatSnapshot> =>
      ipcRenderer.invoke(CHANNELS.chatOpen, conversationId) as Promise<ChatSnapshot>,
    list: (options?: { limit?: number }): Promise<readonly ChatConversation[]> =>
      ipcRenderer.invoke(CHANNELS.chatList, options) as Promise<readonly ChatConversation[]>,
    rename: (conversationId: string, title: string): Promise<boolean> =>
      ipcRenderer.invoke(CHANNELS.chatRename, { conversationId, title }) as Promise<boolean>,
    remove: (conversationId: string): Promise<boolean> =>
      ipcRenderer.invoke(CHANNELS.chatDelete, conversationId) as Promise<boolean>,
    onUpdate: (listener: (update: ChatUpdate) => void): (() => void) => {
      // The event is dropped rather than forwarded: it carries a `sender` handle
      // back into the window, and nothing in the renderer needs one.
      const forward = (_event: IpcRendererEvent, update: ChatUpdate): void => {
        listener(update);
      };
      ipcRenderer.on(CHANNELS.chatUpdate, forward);
      return () => {
        ipcRenderer.removeListener(CHANNELS.chatUpdate, forward);
      };
    },
  },
});
