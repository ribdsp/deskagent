/**
 * Copying text out of the panel.
 *
 * `navigator.clipboard.writeText` is tried first and can still fail here: it needs the
 * document to be focused and, in Electron, a session that grants `clipboard-write` --
 * neither of which this app has arranged. So the old `execCommand` path is kept behind it,
 * because the alternative is a copy button that works in development and silently does
 * nothing in the build people actually run.
 *
 * A main-process clipboard channel would be the tidier answer, and one arrives with the
 * clipboard tool later. This stays inside the renderer because copying a code block is
 * not the model's business.
 */
export async function copyText(text: string): Promise<boolean> {
  if (text === "") return false;

  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return copyBySelection(text);
  }
}

function copyBySelection(text: string): boolean {
  const holder = document.createElement("textarea");
  holder.value = text;
  // Off-screen rather than hidden: `display: none` cannot be selected, and a visible
  // element would scroll the panel as it takes focus.
  holder.setAttribute("aria-hidden", "true");
  holder.style.position = "fixed";
  holder.style.top = "-1000px";
  holder.style.opacity = "0";
  document.body.append(holder);

  try {
    holder.select();
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    holder.remove();
  }
}
