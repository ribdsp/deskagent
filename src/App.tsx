import { ChatPanel } from "./components/chat/ChatPanel";

/**
 * The panel is the app: one window, one surface, no routes.
 *
 * Nothing lives here beyond that fact. State belongs to the main process and is read
 * through the bridge inside `ChatPanel`, which is what lets this window be destroyed and
 * rebuilt without touching the conversation.
 */
export function App() {
  return <ChatPanel />;
}
