import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import type { Plugin } from "@opencode/plugin";
import plugin, {
  DEFAULT_AGENTROUTER_ORIGIN,
  PROVIDER_ID,
  inspectStreamInitialChunks,
  installAgentRouterFetchHook,
} from "../index.js";

const MODEL = "deepseek-v4.1-flash";
const CHAT_URL = `${DEFAULT_AGENTROUTER_ORIGIN}/v1/chat/completions`;
const frame = (value: unknown) => `data: ${JSON.stringify(value)}\n\n`;
const chat = (choices: unknown[], usage: unknown = null) => frame({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: MODEL, choices, usage });
const DONE = "data: [DONE]\n\n";
const EMPTY = chat([], { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }) + DONE;
const TEXT = chat([{ index: 0, delta: { role: "assistant", content: "OK" } }]);
const FINISH = chat([{ index: 0, delta: { content: "" }, finish_reason: "stop" }], { prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 });

function sse(body: string, chunkSize = body.length || 1): Response {
  const bytes = new TextEncoder().encode(body);
  let offset = 0;
  return new Response(new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(offset, offset += chunkSize));
    },
  }), { headers: { "Content-Type": "text/event-stream" } });
}

async function tempState(t: TestContext): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "agentrouter-stream-"));
  t.after(() => rm(dir, { recursive: true }));
  return dir;
}

test("streams without any output are reported as empty", async () => {
  for (const body of [EMPTY, EMPTY.trimEnd(), DONE, ""]) for (const size of [1, 7, 4096]) {
    const { error } = await inspectStreamInitialChunks(sse(body, size));
    assert.match(error ?? "", /empty stream/, JSON.stringify({ body, size }));
  }
});

test("streams with output, or from other protocols, pass through unchanged", async () => {
  for (const body of [
    TEXT + FINISH + DONE,
    // A usage-only first chunk is not an empty stream when output follows.
    chat([], { prompt_tokens: 5, completion_tokens: 0, total_tokens: 5 }) + TEXT + FINISH + DONE,
    // Gemini reports a blocked prompt without candidates.
    frame({ promptFeedback: { blockReason: "SAFETY" } }),
    `event: message_start\n${frame({ type: "message_start", message: {} })}event: message_stop\n${frame({ type: "message_stop" })}`,
    frame({ type: "response.created", response: { status: "in_progress" } }) + frame({ type: "response.completed", response: { status: "completed" } }),
  ]) for (const size of [1, 7, 4096]) {
    const { response, error } = await inspectStreamInitialChunks(sse(body, size));
    assert.equal(error, undefined);
    assert.equal(await response.text(), body);
  }
});

test("the transport retries an empty stream", async (t) => {
  const stateDir = await tempState(t);
  const run = async (bodies: string[], maxRetries: number) => {
    let calls = 0;
    const transport = installAgentRouterFetchHook({
      baseURL: DEFAULT_AGENTROUTER_ORIGIN,
      stateDir,
      minIntervalMs: 0,
      maxRetries,
      wait: async () => {},
      fetch: async () => sse(bodies[Math.min(calls++, bodies.length - 1)]!),
    });
    const response = await transport(CHAT_URL, { method: "POST", body: JSON.stringify({ model: MODEL, stream: true, messages: [{ role: "user", content: "hi" }] }) });
    return { calls, response, text: await response.text() };
  };

  const recovered = await run([EMPTY, TEXT + FINISH + DONE], 3);
  assert.equal(recovered.calls, 2);
  assert.equal(recovered.response.status, 200);
  assert.equal(recovered.text, TEXT + FINISH + DONE);

  const exhausted = await run([EMPTY], 2);
  assert.equal(exhausted.calls, 3);
  assert.equal(exhausted.response.ok, false);
  assert.match(exhausted.text, /empty stream/);
});

test("chat models request usage so the gateway sends the finish chunk", async (t) => {
  const home = await tempState(t);
  const { XDG_CONFIG_HOME, XDG_STATE_HOME } = process.env;
  process.env.XDG_CONFIG_HOME = process.env.XDG_STATE_HOME = home;
  t.after(() => {
    for (const [name, value] of Object.entries({ XDG_CONFIG_HOME, XDG_STATE_HOME })) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  });
  t.mock.method(globalThis, "fetch", async () => Response.json({
    success: true,
    data: [{ model_name: MODEL, supported_endpoint_types: ["openai"], model_ratio: 4, completion_ratio: 4, enable_groups: ["default"] }],
  }));

  const hooks = new Map<string, (event: any) => unknown>();
  const noop = async () => {};
  await plugin.setup({
    integration: { transform: noop, connection: { active: noop } },
    provider: { transform: noop, reload: noop },
    aisdk: { async hook(name: string, run: (event: any) => unknown) { hooks.set(name, run); } },
    session: { hook: noop, synthetic: noop },
    command: { transform: noop },
    tool: { transform: noop },
  } as unknown as Plugin.Context);

  // Mirrors the gateway: the finish chunk is only sent when usage was requested.
  const event: any = {
    model: { providerID: PROVIDER_ID, modelID: MODEL },
    options: {
      apiKey: "sk-test-key",
      fetch: async (input: RequestInfo | URL, init?: RequestInit) => {
        const body = await new Request(input, init).json() as { stream_options?: { include_usage?: boolean } };
        return sse(TEXT + (body.stream_options?.include_usage ? FINISH : "") + DONE);
      },
    },
  };
  await hooks.get("sdk")!(event);
  const { stream } = await event.sdk.languageModel(MODEL).doStream({ prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }] });
  const parts: any[] = [];
  for await (const part of stream) parts.push(part);
  assert.deepEqual(parts.filter(part => part.type === "error"), []);
  const finish = parts.find(part => part.type === "finish");
  assert.equal(finish?.finishReason.unified, "stop");
  assert.equal(finish?.usage.inputTokens.total, 5);
});
