import { z } from "zod";
import { CHANNELS } from "../channel_names";
import { defineChannel } from "../validate";

/**
 * Hiding the panel. The renderer asks; the main process decides -- the window is
 * not something the renderer is allowed to hold a handle to.
 *
 * There is no `panel:quit`, and there will not be one. Quitting lives in the tray.
 */
export const panelHide = defineChannel(CHANNELS.panelHide, z.void(), z.void());
