import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { Model, Plugin } from "@opencode/plugin";
import type { CommandDefinition } from "@opencode/plugin/promise/command";
import type { ProviderEditor } from "@opencode/plugin/promise/provider";
import { SessionID } from "@opencode/schema/session-id";
import plugin, {
  DEFAULT_AGENTROUTER_ORIGIN,
  MIRROR_AGENTROUTER_ORIGIN,
  PROVIDER_ID,
  buildModelsFromPricing,
  extractModelFromUrl,
  formatModelGroups,
  getFallbackModelId,
  installAgentRouterFetchHook,
  isAgentRouterUrl,
  isSameWireApi,
  manage,
  normalizeAgentRouterOrigin,
  probeModelQuota,
} from "../index.js";

function pricingModel(model_name: string, ...supported_endpoint_types: string[]) {
  return { model_name, supported_endpoint_types, model_ratio: 2, completion_ratio: 3, enable_groups: ["default"] };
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
  assert.deepEqual(available(), [...liveNames.keys()].map(id => `${PROVIDER_ID}/${id}`));
  for (const [id, name] of liveNames) assert.equal(models.get(`${PROVIDER_ID}/${id}`)?.name, name);
  assert.equal(models.get(`${PROVIDER_ID}/gpt-6.2-sol`)?.package, "aisdk:@ai-sdk/openai");
  assert.equal(models.get(`${PROVIDER_ID}/deepseek-v4.1-flash`)?.package, "aisdk:@ai-sdk/openai-compatible");
  assert.equal(models.get(`${PROVIDER_ID}/gemini-4-carbon`)?.package, "aisdk:@ai-sdk/google");
  assert.equal(models.get(`${PROVIDER_ID}/gemini-4-neon`)?.package, "aisdk:@ai-sdk/google");
  assert.deepEqual(
    models.get(`${PROVIDER_ID}/gemini-4-neon`)?.variants?.map(v => v.id),
    ["low", "medium", "high", "xhigh"],
  );

  const sync = commands.get("agentrouter_sync")!;
  const sessionID = SessionID.create();
  const runSync = () => sync.execute({ sessionID, delivery: "queue", prompt: { text: "" } });
  pricing = [
    pricingModel("new-responses", "openai-response"),
    pricingModel("new-messages", "anthropic"),
    pricingModel("gemini-4-pro", "gemini"),
  ];
  const updated = [
    `${PROVIDER_ID}/new-responses`,
    `${PROVIDER_ID}/new-messages`,
    `${PROVIDER_ID}/gemini-4-pro`,
  ];
  await runSync();
  assert.deepEqual(available(), updated);
  assert.deepEqual(report.split("\n").slice(1), updated);
  assert.equal(models.get(updated[0])?.package, "aisdk:@ai-sdk/openai");
  assert.equal(models.get(updated[1])?.package, "aisdk:@ai-sdk/anthropic");
  assert.equal(models.get(updated[2])?.package, "aisdk:@ai-sdk/google");

  pricing = [pricingModel("gpt-6.1-sol", "openai"), pricingModel("claude-opus-4-8", "anthropic")];
  const returned = new Map([
    [`${PROVIDER_ID}/gpt-6.1-sol`, "GPT 6.1 Sol"],
    [`${PROVIDER_ID}/claude-opus-4-8`, "Claude Opus 4.8"],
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

test("v3.0.0 helpers: active defaults, pricing units, mirror, fallback, and native Gemini probes", async (t) => {
  const home = await mkdtemp(join(tmpdir(), "agentrouter-v3-"));
  const { XDG_CONFIG_HOME, XDG_STATE_HOME, AGENTROUTER_BASE_URL } = process.env;
  process.env.XDG_CONFIG_HOME = process.env.XDG_STATE_HOME = home;
  delete process.env.AGENTROUTER_BASE_URL;
  t.after(async () => {
    for (const [name, value] of Object.entries({ XDG_CONFIG_HOME, XDG_STATE_HOME, AGENTROUTER_BASE_URL })) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await rm(home, { recursive: true });
  });

  // Active defaults without live/cached pricing
  const defaults = buildModelsFromPricing(null, MIRROR_AGENTROUTER_ORIGIN);
  assert.deepEqual(
    defaults.models.map(m => m.id),
    ["gpt-6.2-sol", "gpt-6.2-astra", "deepseek-v4.1-flash", "gemini-4-carbon", "gemini-4-neon"],
  );
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-sol")?.cost.input, 12);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-sol")?.cost.output, 60);
  assert.equal(defaults.models.find(m => m.id === "gemini-4-neon")?.baseUrl, `${MIRROR_AGENTROUTER_ORIGIN}/v1beta`);
  assert.equal(defaults.models.find(m => m.id === "gemini-4-neon")?.api, "google-generative-ai");

  // Origin / URL / wire / group / fallback helpers
  assert.equal(normalizeAgentRouterOrigin("https://ps.air-outer.com/v1beta/"), MIRROR_AGENTROUTER_ORIGIN);
  assert.equal(isAgentRouterUrl("https://ps.air-outer.com/v1beta/models/gemini-4-neon:generateContent"), true);
  assert.equal(extractModelFromUrl("https://agentrouter.org/v1beta/models/gemini-4-carbon:streamGenerateContent"), "gemini-4-carbon");
  assert.equal(isSameWireApi("https://agentrouter.org/v1/responses", "gpt-6.2-sol"), true);
  assert.equal(isSameWireApi("https://agentrouter.org/v1/responses", "deepseek-v4.1-flash"), false);
  assert.equal(isSameWireApi("https://agentrouter.org/v1beta/models/gemini-4-neon:generateContent", "gpt-6.2-sol"), false);
  assert.equal(formatModelGroups(["default", "core"]), "default+");
  assert.equal(formatModelGroups(["core", "svip", "test"]), "core, svip");
  assert.equal(getFallbackModelId("gpt-6.2-sol", null), "deepseek-v4.1-flash");
  assert.equal(getFallbackModelId("deepseek-v4.1-flash", null, undefined, { fallbackModel: "gemini-4-neon" }), "gemini-4-neon");

  // Mirror & fallback management
  assert.match(await manage("mirror"), new RegExp(MIRROR_AGENTROUTER_ORIGIN.replace(/\./g, "\\.")));
  assert.match(await manage("mirror", "default"), new RegExp(DEFAULT_AGENTROUTER_ORIGIN.replace(/\./g, "\\.")));
  assert.match(await manage("mirror", "ps"), new RegExp(MIRROR_AGENTROUTER_ORIGIN.replace(/\./g, "\\.")));
  assert.match(await manage("fallback", "agentrouter/deepseek-v4.1-flash"), /deepseek-v4\.1-flash/);
  await assert.rejects(manage("fallback", "gpt-6.1-sol"), /decommissioned/);
  assert.match(await manage("fallback", "auto"), /automatic/);

  // Probe bypass header & native Gemini probe
  const seenHeaders: Headers[] = [];
  const seenUrls: string[] = [];
  const transport = installAgentRouterFetchHook({
    baseURL: DEFAULT_AGENTROUTER_ORIGIN,
    stateDir: home,
    minIntervalMs: 10000,
    fetch: async (input, init) => {
      const req = new Request(input, init);
      seenUrls.push(req.url);
      seenHeaders.push(req.headers);
      return Response.json({ ok: true });
    },
  });
  const probe = await probeModelQuota("gemini-4-neon", "sk-test-key", false, false, DEFAULT_AGENTROUTER_ORIGIN, transport, true);
  assert.equal(probe.status, "READY");
  assert.equal(seenUrls[0], `${DEFAULT_AGENTROUTER_ORIGIN}/v1beta/models/gemini-4-neon:generateContent`);
  assert.equal(seenHeaders[0]?.get("x-goog-api-key"), "sk-test-key");
  assert.equal(seenHeaders[0]?.get("x-agentrouter-probe"), null);
});
