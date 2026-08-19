/**
 * Channel names, kept apart from the schemas on purpose.
 *
 * The preload script needs the names and nothing else; importing them from here
 * keeps zod -- and everything else the contracts pull in -- out of the sandboxed
 * preload bundle.
 */

export const CHANNELS = {
  panelHide: "panel:hide",
  chatSend: "chat:send",
  chatCancel: "chat:cancel",
  /** Asked for on mount, and again after a reload: one call repaints the panel. */
  chatState: "chat:state",
  /** Switches which conversation is on screen. Null clears it for a new one. */
  chatOpen: "chat:open",
  chatList: "chat:list",
  chatRename: "chat:rename",
  chatDelete: "chat:delete",
  /** The one channel main talks on unprompted. Deltas, and the end of a turn. */
  chatUpdate: "chat:update",
} as const;

export type ChannelName = (typeof CHANNELS)[keyof typeof CHANNELS];
