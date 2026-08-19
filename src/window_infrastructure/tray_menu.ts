/**
 * What the tray menu says. Pure, so the one place the app can actually be quit
 * from is covered by a test rather than by clicking it.
 */

export interface TrayActions {
  togglePanel(): void;
  quit(): void;
}

export interface TrayMenuItem {
  readonly label?: string;
  readonly type?: "separator";
  readonly click?: () => void;
}

export const TRAY_TOOLTIP = "deskagent -- click to show the panel";

/**
 * The label has to read as the *action*, not the state, and it is rebuilt each
 * time the menu opens so it never claims "Show panel" while the panel is visible.
 */
export function panelTrayMenu(isPanelVisible: boolean, actions: TrayActions): TrayMenuItem[] {
  return [
    { label: isPanelVisible ? "Hide panel" : "Show panel", click: actions.togglePanel },
    { type: "separator" },
    // The only exit. Closing the panel hides it; this is what ends the session.
    { label: "Quit deskagent", click: actions.quit },
  ];
}
