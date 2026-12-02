import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { Model, Plugin } from "@opencode/plugin";
import type { CommandDefinition } from "@opencode/plugin/promise/command";
import type { ProviderEditor } from "@opencode/plugin/promise/provider";
import { SessionID } from "@opencode/schema/session-id";
import plugin, { PROVIDERS } from "../index.js";

function pricingModel(model_name: string, ...supported_endpoint_types: string[]) {
  return { model_name, supported_endpoint_types, model_ratio: 2, completion_ratio: 3 };
}

test("the model picker follows the gateway catalog at startup and after sync", async (t) => {
  const home = await mkdtemp(join(tmpdir(), "agentrouter-catalog-"));
  const { XDG_CONFIG_HOME, XDG_STATE_HOME } = process.env;
  process.env.XDG_CONFIG_HOME = process.env.XDG_STATE_HOME = home;
  t.after(async () => {
    for (const [name, value] of Object.entries({ XDG_CONFIG_HOME, XDG_STATE_HOME })) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await rm(home, { recursive: true });
  });

  const liveNames = new Map([
    ["gpt-6.2-sol", "GPT 6.2 Sol"],
    ["gemini-4-carbon", "Gemini 4 Carbon"],
    ["gemini-4-neon", "Gemini 4 Neon"],
    ["deepseek-v4.1-flash", "DeepSeek V4.1 Flash"],
    ["new-chat", "new-chat"],
  ]);
  let pricing = [...liveNames.keys()].map(id => pricingModel(id, "openai"));
  let offline = false;
  t.mock.method(globalThis, "fetch", async (url: string) => {
    assert.equal(String(url), "https://agentrouter.org/api/pricing");
    return offline ? new Response(null, { status: 503 }) : Response.json({ success: true, data: pricing });
  });

  const commands = new Map<string, CommandDefinition>();
  const models = new Map<string, Model.Info>();
  const providerEditor = {
    remove() {},
    add({ models: entries }: Parameters<ProviderEditor["add"]>[0]) {
      for (const model of entries) models.set(`${model.providerID}/${model.id}`, model);
    },
  } satisfies Pick<ProviderEditor, "remove" | "add">;
  const registrations: ((editor: typeof providerEditor) => void)[] = [];
  async function reload() {
    models.clear();
    for (const register of registrations) register(providerEditor);
  }

  let report = "";
  const ctx = {
    integration: { async transform() {}, connection: { async active() {} } },
    provider: {
      async transform(register: (editor: typeof providerEditor) => void) {
        registrations.push(register);
        await reload();
      },
      reload,
    },
    aisdk: { async hook() {} },
    session: { async hook() {}, async synthetic({ text }: { text: string }) { report = text; } },
    command: { async transform(register: (editor: { add(command: CommandDefinition): void }) => void) {
      register({ add: command => commands.set(command.name, command) });
    } },
    tool: { async transform() {} },
  } as unknown as Plugin.Context;
  await plugin.setup(ctx);
  const available = () => [...models].filter(([, model]) => model.enabled).map(([id]) => id);
  assert.deepEqual(available(), [...liveNames.keys()].map(id => `${PROVIDERS.openai}/${id}`));
  for (const [id, name] of liveNames) assert.equal(models.get(`${PROVIDERS.openai}/${id}`)?.name, name);

  const sync = commands.get("agentrouter_sync")!;
  const sessionID = SessionID.create();
  const runSync = () => sync.execute({ sessionID, delivery: "queue", prompt: { text: "" } });
  pricing = [pricingModel("new-responses", "openai-response"), pricingModel("new-messages", "anthropic")];
  const updated = [`${PROVIDERS.openai}/new-responses`, `${PROVIDERS.anthropic}/new-messages`];
  await runSync();
  assert.deepEqual(available(), updated);
  assert.deepEqual(report.split("\n").slice(1), updated);
  assert.equal(models.get(updated[0])?.package, "aisdk:@ai-sdk/openai");
  assert.equal(models.get(updated[1])?.package, "aisdk:@ai-sdk/anthropic");

  pricing = [pricingModel("gpt-6.1-sol", "openai"), pricingModel("claude-opus-4-8", "anthropic")];
  const returned = new Map([
    [`${PROVIDERS.openai}/gpt-6.1-sol`, "GPT 6.1 Sol"],
    [`${PROVIDERS.anthropic}/claude-opus-4-8`, "Claude Opus 4.8"],
  ]);
  await runSync();
  assert.deepEqual(available(), [...returned.keys()]);
  for (const [id, name] of returned) assert.equal(models.get(id)?.name, name);

  offline = true;
  await runSync();
  assert.match(report, /loaded from cache/);
  assert.deepEqual(available(), [...returned.keys()]);

  offline = false;
  pricing = [];
  await runSync();
  assert.deepEqual(available(), []);

  offline = true;
  await runSync();
  assert.match(report, /loaded from cache/);
  assert.deepEqual(available(), []);
});
