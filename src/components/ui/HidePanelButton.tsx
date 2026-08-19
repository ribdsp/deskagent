/**
 * The panel's X.
 *
 * It hides -- it does not quit, and there is no channel it could use to quit even
 * if it tried. The session, and any answer still streaming in the main process,
 * outlives the window; the way back in is the tray icon or the global hotkey.
 *
 * With no preload bridge there is nothing to call, so the button says so rather
 * than looking present and doing nothing.
 */
export function HidePanelButton() {
  const panel = window.deskagent?.panel;

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    // Dropping focus before the window goes away: a focused button stays focused
    // while hidden, so the panel would come back from the tray with a focus ring
    // sitting on its own close button.
    event.currentTarget.blur();
    void panel?.hide().catch((error: unknown) => {
      console.error("[panel] hide was refused", error);
    });
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={!panel}
      aria-label="Hide panel (the session keeps running)"
      title="Hide panel &mdash; reopen from the notification area"
      className="-mr-1 grid size-6 place-items-center rounded text-muted transition-colors hover:bg-raised hover:text-ink focus-visible:ring-1 focus-visible:ring-signal focus-visible:outline-none active:bg-sunken disabled:pointer-events-none disabled:opacity-40"
    >
      {/* Drawn rather than typed: a text glyph would inherit the font's own
          optical centring and sit a pixel high at this size. */}
      <svg viewBox="0 0 12 12" aria-hidden="true" className="size-3">
        <path
          d="M2.5 2.5 L9.5 9.5 M9.5 2.5 L2.5 9.5"
          stroke="currentColor"
          strokeWidth="1.25"
          strokeLinecap="round"
        />
      </svg>
    </button>
  );
}
