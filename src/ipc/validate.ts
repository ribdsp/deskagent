import type { ZodType } from "zod";
import type { ChannelName } from "./channel_names";

/**
 * The boundary between the renderer and everything that can actually do damage.
 *
 * The renderer displays markdown written by a language model, so it is treated as
 * hostile by construction: every payload crossing into the main process is parsed
 * against a schema first, and a handler never sees a shape it did not ask for.
 *
 * The other direction is not symmetrical, and deliberately so. Schemas on responses
 * and pushes exist to give both sides one written-down shape, not to check main's own
 * output: the renderer already has to treat every string it renders as untrusted text,
 * so re-parsing it on the way out would buy nothing it does not already pay for.
 */

export interface IpcChannel<Request, Response> {
  readonly name: ChannelName;
  readonly request: ZodType<Request>;
  readonly response: ZodType<Response>;
}

export function defineChannel<Request, Response>(
  name: ChannelName,
  request: ZodType<Request>,
  response: ZodType<Response>,
): IpcChannel<Request, Response> {
  return { name, request, response };
}

/**
 * Wraps a handler so it only ever runs on a validated payload.
 *
 * The rejection message names the channel but never echoes the payload back: an
 * echo is how a value that should have stayed in the main process ends up in a
 * renderer error message.
 */
export function guard<Request, Response>(
  channel: IpcChannel<Request, Response>,
  handler: (request: Request) => Response | Promise<Response>,
): (event: unknown, payload: unknown) => Promise<Response> {
  return async (_event: unknown, payload: unknown): Promise<Response> => {
    const parsed = channel.request.safeParse(payload);
    if (!parsed.success) {
      throw new Error(`${channel.name}: rejected a payload that does not match its contract`);
    }
    return handler(parsed.data);
  };
}

/**
 * A channel main sends on without being asked.
 *
 * Needed because a turn is owned by the main process: deltas arrive while the renderer
 * is doing nothing, and `invoke` has no shape for that.
 */
export interface IpcPushChannel<Payload> {
  readonly name: ChannelName;
  readonly payload: ZodType<Payload>;
}

export function definePush<Payload>(
  name: ChannelName,
  payload: ZodType<Payload>,
): IpcPushChannel<Payload> {
  return { name, payload };
}

/** As much of Electron's `WebContents` as a push needs. */
export interface PushTarget {
  isDestroyed(): boolean;
  send(channel: string, payload: unknown): void;
}

/**
 * Sends one update to a window, and reports whether it landed.
 *
 * Every failure here is expected rather than exceptional: the panel may not exist yet,
 * may have been closed, or may be torn down between the check and the send. Callers are
 * detached turns, where a throw would surface nowhere, so this returns false instead --
 * and the panel's way back into sync is to ask for the state again, not to be told.
 */
export function pushTo<Payload>(
  target: PushTarget | undefined,
  channel: IpcPushChannel<Payload>,
  payload: Payload,
): boolean {
  if (!target || target.isDestroyed()) return false;
  try {
    target.send(channel.name, payload);
    return true;
  } catch (error: unknown) {
    console.error(`[ipc] ${channel.name} could not be delivered`, error);
    return false;
  }
}
