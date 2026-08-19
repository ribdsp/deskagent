import { describe, expect, it } from "vitest";
import { Secret } from "@/config/secret";
import type { ModelConfig, ProviderConfig } from "@/config/schema";
import {
  ProviderConfigError,
  type TurnMessage,
  buildResponsesRequest,
} from "@/provider/responses_request";

const provider: ProviderConfig = {
  baseUrl: "https://gateway.example.com/v1",
  api: "responses",
  timeoutMs: 120_000,
};

const model: ModelConfig = {
  chat: "deskagent/chat",
  transcribe: null,
  speak: null,
  image: null,
  video: null,
  temperature: 0.7,
  maxOutputTokens: 4096,
  reasoningSummary: "auto",
};

const apiKey = new Secret("sk-test-0123456789abcdef");

const hello: readonly TurnMessage[] = [
  { role: "user", content: [{ kind: "text", text: "what am I looking at?" }] },
];

/** The request as the gateway would read it. */
function build(
  overrides: {
    provider?: Partial<ProviderConfig>;
    model?: Partial<ModelConfig>;
    apiKey?: Secret;
    messages?: readonly TurnMessage[];
    instructions?: string;
  } = {},
) {
  const request = buildResponsesRequest({
    provider: { ...provider, ...overrides.provider },
    model: { ...model, ...overrides.model },
    apiKey: overrides.apiKey ?? apiKey,
    messages: overrides.messages ?? hello,
    instructions: overrides.instructions,
  });
  return { request, body: JSON.parse(request.body) as Record<string, unknown> };
}

describe("buildResponsesRequest", () => {
  it.each([
    ["https://gateway.example.com/v1", "https://gateway.example.com/v1/responses"],
    ["https://gateway.example.com/v1/", "https://gateway.example.com/v1/responses"],
  ])("posts %s to %s", (baseUrl, expected) => {
    // A trailing slash in a profile is a typo, not a different endpoint.
    const { request } = build({ provider: { baseUrl } });

    expect(request.method).toBe("POST");
    expect(request.url).toBe(expected);
  });

  it("signs the request and asks for a stream", () => {
    const { request } = build();

    expect(request.headers).toEqual({
      authorization: "Bearer sk-test-0123456789abcdef",
      "content-type": "application/json",
      accept: "text/event-stream",
    });
  });

  it("keeps the key out of the body", () => {
    // The header is the only place it belongs. A key in the body would be stored in
    // whatever logs the gateway keeps of request payloads.
    const { request } = build();

    expect(request.body).not.toContain("sk-test");
  });

  it("asks for a stream, by the name the gateway knows", () => {
    const { body } = build();

    expect(body).toMatchObject({ model: "deskagent/chat", stream: true, max_output_tokens: 4096 });
  });

  it("sends the temperature it was configured with", () => {
    expect(build().body.temperature).toBe(0.7);
  });

  it("omits the temperature when the profile leaves it out", () => {
    // Reasoning models reject `temperature` outright, so "do not send it" has to be
    // expressible -- otherwise those models cannot be used at all.
    const { body } = build({ model: { temperature: null } });

    expect(body).not.toHaveProperty("temperature");
  });

  it("asks for a reasoning summary when the profile wants one", () => {
    expect(build().body.reasoning).toEqual({ summary: "auto" });
  });

  it("says nothing about reasoning when the profile turns it off", () => {
    // Sending `reasoning` to a model that has none is a 400, not a no-op.
    const { body } = build({ model: { reasoningSummary: "off" } });

    expect(body).not.toHaveProperty("reasoning");
  });

  it("carries a user turn as input text", () => {
    const { body } = build();

    expect(body.input).toEqual([
      { role: "user", content: [{ type: "input_text", text: "what am I looking at?" }] },
    ]);
  });

  it("carries a pasted image beside the text it came with", () => {
    const { body } = build({
      messages: [
        {
          role: "user",
          content: [
            { kind: "text", text: "what is this?" },
            { kind: "image", dataUrl: "data:image/png;base64,iVBORw0KGgo=" },
          ],
        },
      ],
    });

    expect(body.input).toEqual([
      {
        role: "user",
        content: [
          { type: "input_text", text: "what is this?" },
          { type: "input_image", image_url: "data:image/png;base64,iVBORw0KGgo=" },
        ],
      },
    ]);
  });

  it("carries an earlier answer as output text, which is a different wire type", () => {
    // Sending an assistant turn as `input_text` is rejected. This is the one asymmetry
    // in the format, and the transcript replays through it on every turn.
    const { body } = build({
      messages: [
        { role: "user", content: [{ kind: "text", text: "hi" }] },
        { role: "assistant", content: [{ kind: "text", text: "Mixxx." }] },
        { role: "user", content: [{ kind: "text", text: "and now?" }] },
      ],
    });

    expect(body.input).toEqual([
      { role: "user", content: [{ type: "input_text", text: "hi" }] },
      { role: "assistant", content: [{ type: "output_text", text: "Mixxx." }] },
      { role: "user", content: [{ type: "input_text", text: "and now?" }] },
    ]);
  });

  it("passes the system prompt as instructions when there is one", () => {
    expect(build({ instructions: "You sit on the right edge of a screen." }).body.instructions).toBe(
      "You sit on the right edge of a screen.",
    );
  });

  it("omits instructions rather than sending an empty one", () => {
    expect(build().body).not.toHaveProperty("instructions");
    expect(build({ instructions: "   " }).body).not.toHaveProperty("instructions");
  });

  it("refuses to build an unsigned request", () => {
    // Better to fail here than to send the transcript somewhere that will reject it --
    // the request has already left the machine by then.
    expect(() => build({ apiKey: new Secret("") })).toThrow(ProviderConfigError);
  });

  it("refuses to build when the profile names no chat model", () => {
    expect(() => build({ model: { chat: null } })).toThrow(/model\.chat/);
  });

  it("refuses to build a turn with nothing in it", () => {
    expect(() => build({ messages: [] })).toThrow(ProviderConfigError);
  });

  it("refuses a message with no content", () => {
    expect(() => build({ messages: [{ role: "user", content: [] }] })).toThrow(ProviderConfigError);
  });
});
