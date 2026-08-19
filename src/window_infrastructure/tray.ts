import { Menu, Tray, nativeImage } from "electron";
import { TRAY_ICON_16_PNG_BASE64, TRAY_ICON_32_PNG_BASE64 } from "./tray_icon";
import { TRAY_TOOLTIP, type TrayActions, panelTrayMenu } from "./tray_menu";

/**
 * The tray icon: how the panel comes back after it has been closed, and the only
 * place the app can be quit from.
 *
 * Windows may file the icon away in the notification area's overflow ("hidden
 * icons") rather than showing it directly -- that is the user's setting, not
 * something the app can override, which is exactly why a global hotkey exists too.
 */
export function createPanelTray(actions: TrayActions, isPanelVisible: () => boolean): Tray {
  const icon = nativeImage.createEmpty();
  icon.addRepresentation({ scaleFactor: 1, dataURL: `data:image/png;base64,${TRAY_ICON_16_PNG_BASE64}` });
  icon.addRepresentation({ scaleFactor: 2, dataURL: `data:image/png;base64,${TRAY_ICON_32_PNG_BASE64}` });

  const tray = new Tray(icon);
  tray.setToolTip(TRAY_TOOLTIP);

  // A left click is the fast path: show the panel, or hide it again.
  tray.on("click", actions.togglePanel);

  // Built on demand rather than through `setContextMenu`, so the Show/Hide label
  // reflects the panel's state at the moment the menu opens.
  tray.on("right-click", () => {
    tray.popUpContextMenu(Menu.buildFromTemplate(panelTrayMenu(isPanelVisible(), actions)));
  });

  return tray;
}
