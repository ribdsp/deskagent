import { ipcMain } from "electron";
import { panelHide } from "../contracts/panel";
import { guard } from "../validate";

/**
 * What the panel channels are allowed to reach. A narrow port rather than the
 * BrowserWindow itself, so a handler cannot quietly grow the ability to resize,
 * navigate or close the window.
 */
export interface PanelPort {
  hide(): void;
}

export function registerPanelHandlers(port: PanelPort): void {
  ipcMain.handle(
    panelHide.name,
    guard(panelHide, () => {
      port.hide();
    }),
  );
}
