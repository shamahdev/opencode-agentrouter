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
  applyAgentRouterUserAgentHeader,
  beforeProviderRequest,
  buildModelsFromPricing,
  classifyFailure,
  extractModelFromUrl,
  fetchTokenModels,
  formatModelGroups,
  getFallbackModelId,
  installAgentRouterFetchHook,
  isAgentRouterUrl,
  isDecommissionedModel,
  isModelEnabledForFilter,
  isPublicAgentRouterGroups,
  isSameWireApi,
  listPricingGroups,
  loadCachedTokenModels,
  manage,
  normalizeAgentRouterOrigin,
  probeModelQuota,
  resolveModelFilter,
  sanitizeOpenAiTools,
  sanitizeResponsesInput,
  saveCachedTokenModels,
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

  // Active defaults without live/cached pricing (deepseek-v4.1-flash has registerOffline: false)
  const defaults = buildModelsFromPricing(null, MIRROR_AGENTROUTER_ORIGIN);
  assert.deepEqual(
    defaults.models.map(m => m.id),
    ["gpt-6.2-sol", "gpt-6.2-astra", "gemini-4-carbon", "gemini-4-neon"],
  );
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-sol")?.cost.input, 4);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-sol")?.cost.output, 20);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-sol")?.compat?.supportsStrictMode, true);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-astra")?.cost.input, 8);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-astra")?.cost.output, 40);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-astra")?.contextWindow, 1050000);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-astra")?.maxTokens, 128000);
  assert.equal(defaults.models.find(m => m.id === "gpt-6.2-astra")?.compat?.supportsStrictMode, true);
  assert.equal(defaults.models.find(m => m.id === "gemini-4-neon")?.baseUrl, `${MIRROR_AGENTROUTER_ORIGIN}/v1beta`);
  assert.equal(defaults.models.find(m => m.id === "gemini-4-neon")?.api, "google-generative-ai");

  // Origin / URL / wire / group / fallback helpers
  assert.equal(normalizeAgentRouterOrigin("https://ps.air-outer.com/v1beta/"), MIRROR_AGENTROUTER_ORIGIN);
  assert.equal(isAgentRouterUrl("https://ps.air-outer.com/v1beta/models/gemini-4-neon:generateContent"), true);
  assert.equal(extractModelFromUrl("https://agentrouter.org/v1beta/models/gemini-4-carbon:streamGenerateContent"), "gemini-4-carbon");
  assert.equal(isSameWireApi("https://agentrouter.org/v1/responses", "gpt-6.2-sol"), true);
  assert.equal(isSameWireApi("https://agentrouter.org/v1/responses", "deepseek-v4.1-flash"), false);
  assert.equal(isSameWireApi("https://agentrouter.org/v1beta/models/gemini-4-neon:generateContent", "gpt-6.2-sol"), false);
  assert.equal(isPublicAgentRouterGroups(undefined), true);
  assert.equal(isPublicAgentRouterGroups(["default", "test"]), true);
  assert.equal(isPublicAgentRouterGroups(["core"]), true);
  assert.equal(isPublicAgentRouterGroups(["test", "internal"]), false);
  assert.equal(formatModelGroups(["default", "core"]), "default+");
  assert.equal(formatModelGroups(["svip", "core", "test", "core1", "neon"]), "core, svip");
  assert.equal(getFallbackModelId("gpt-6.2-sol", null), "gpt-6.2-astra");
  assert.equal(getFallbackModelId("gpt-6.2-astra", null, undefined, { fallbackModel: "gemini-4-neon" }), "gemini-4-neon");

  // Public group filtering and core/svip fallback when current model is the only default-group entry
  const filteredCatalog = buildModelsFromPricing([
    { ...pricingModel("gpt-6.2-sol", "openai-response"), enable_groups: ["default"] },
    { ...pricingModel("gpt-6.2-astra", "openai-response"), enable_groups: ["core", "svip"] },
    { ...pricingModel("deepseek-v4.1-flash", "openai"), enable_groups: ["default"] },
    { ...pricingModel("internal-test-model", "openai"), enable_groups: ["test"] },
  ]);
  assert.deepEqual(
    filteredCatalog.models.map(m => m.id),
    ["gpt-6.2-sol", "gpt-6.2-astra", "deepseek-v4.1-flash"],
  );
  assert.equal(
    getFallbackModelId("gpt-6.2-sol", [
      { ...pricingModel("gpt-6.2-sol", "openai-response"), enable_groups: ["default"] },
      { ...pricingModel("gpt-6.2-astra", "openai-response"), enable_groups: ["core"] },
      { ...pricingModel("internal-test-model", "openai"), enable_groups: ["test"] },
    ]),
    "gpt-6.2-astra",
  );
  assert.equal(isDecommissionedModel("gpt-6.1-sol", null), true);
  assert.equal(
    isDecommissionedModel("gpt-6.1-sol", [{ ...pricingModel("gpt-6.1-sol", "openai-response"), enable_groups: ["default"] }]),
    false,
  );

  // OpenAI Responses API strict: false default on top-level and incremental tools
  const responsesTools: any[] = [
    { type: "function", name: "read", parameters: { type: "object", properties: {} } },
    { type: "function", name: "strict_tool", strict: true, parameters: { type: "object", properties: {} } },
  ];
  sanitizeOpenAiTools(responsesTools, false, true);
  assert.equal(responsesTools[0].strict, false);
  assert.equal(responsesTools[1].strict, true);
  const responsesInput: any[] = [
    { type: "additional_tools", tools: [{ type: "function", name: "late_tool", parameters: { type: "object" } }] },
    { type: "tool_search_output", tools: [{ type: "function", name: "found_tool", parameters: { type: "object" } }] },
  ];
  sanitizeResponsesInput(responsesInput);
  assert.equal(responsesInput[0].tools[0].strict, false);
  assert.equal(responsesInput[1].tools[0].strict, false);
  const transformed = beforeProviderRequest(
    { model: "gpt-6.2-sol", input: [{ role: "user", content: "hi" }], tools: [{ type: "function", name: "bash", parameters: { type: "object" } }] },
    "responses",
  );
  assert.equal(transformed.tools[0].strict, false);

  // 503 no available channel fails fast; generic 503 still retries as service
  assert.equal(classifyFailure(503, '{"error":{"message":"当前分组 default 下对于模型 gpt-6.2-sol 无可用渠道"}}'), null);
  assert.equal(classifyFailure(503, '{"error":{"message":"No available channel for model"}}'), null);
  assert.equal(classifyFailure(503, "Service Unavailable"), "service");

  // User-Agent normalization helper
  const normalizedUa = applyAgentRouterUserAgentHeader({ "user-agent": "node-fetch", "x-custom": "1" });
  assert.match(normalizedUa["User-Agent"], /^opencode\//);
  assert.equal(normalizedUa["user-agent"], undefined);
  assert.equal(normalizedUa["x-custom"], "1");
  const preservedUa = applyAgentRouterUserAgentHeader({ "user-agent": "opencode/2.1.4" });
  assert.equal(preservedUa["User-Agent"], "opencode/2.1.4");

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

  // Probe 503 distinction: no available channel vs generic 503
  const noChannelProbe = await probeModelQuota(
    "gpt-6.2-sol",
    "sk-test-key",
    false,
    true,
    DEFAULT_AGENTROUTER_ORIGIN,
    async () => new Response('{"error":{"message":"无可用渠道"}}', { status: 503 }),
  );
  assert.equal(noChannelProbe.code, 503);
  assert.equal(noChannelProbe.message, "No available channel on gateway");

  const pausedProbe = await probeModelQuota(
    "gpt-6.2-sol",
    "sk-test-key",
    false,
    true,
    DEFAULT_AGENTROUTER_ORIGIN,
    async () => new Response("Service temporarily unavailable", { status: 503 }),
  );
  assert.equal(pausedProbe.code, 503);
  assert.equal(pausedProbe.message, "Channel temporarily paused on gateway (503)");
});

test("account-group and token-scoped /v1/models filtering", async (t) => {
  const home = await mkdtemp(join(tmpdir(), "agentrouter-group-"));
  const { XDG_CONFIG_HOME, XDG_STATE_HOME, AGENTROUTER_GROUP, AGENTROUTER_API_KEY } = process.env;
  process.env.XDG_CONFIG_HOME = process.env.XDG_STATE_HOME = home;
  delete process.env.AGENTROUTER_GROUP;
  delete process.env.AGENTROUTER_API_KEY;
  t.after(async () => {
    for (const [name, value] of Object.entries({ XDG_CONFIG_HOME, XDG_STATE_HOME, AGENTROUTER_GROUP, AGENTROUTER_API_KEY })) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await rm(home, { recursive: true });
  });

  // Mirror current live AgentRouter /api/pricing catalog
  const liveCatalog = [
    { ...pricingModel("deepseek-v4.1-flash", "openai", "anthropic"), model_ratio: 4, completion_ratio: 4, enable_groups: ["default", "probation", "svip", "test", "core"] },
    { ...pricingModel("gemini-4-carbon", "gemini", "openai"), model_ratio: 2, completion_ratio: 5, enable_groups: ["core", "core1", "neon", "svip", "test"] },
    { ...pricingModel("gemini-4-neon", "gemini", "openai"), model_ratio: 2, completion_ratio: 5, enable_groups: ["test", "core", "core1", "neon", "svip"] },
    { ...pricingModel("gpt-6.3-astra", "openai"), model_ratio: 1, completion_ratio: 1, enable_groups: ["core1", "svip", "test"] },
    { ...pricingModel("gemini-4-neon1", "gemini", "openai"), model_ratio: 0.5, completion_ratio: 1, enable_groups: ["neon", "test"] },
  ];

  assert.deepEqual(listPricingGroups(liveCatalog), ["default", "probation", "core", "core1", "svip", "neon"]);
  assert.equal(formatModelGroups(["neon", "test"]), "neon");

  // Unfiltered (public groups): excludes neon-only gemini-4-neon1, includes gpt-6.3-astra via svip
  const publicCatalog = buildModelsFromPricing(liveCatalog);
  assert.deepEqual(
    publicCatalog.models.map(m => m.id),
    ["deepseek-v4.1-flash", "gemini-4-carbon", "gemini-4-neon", "gpt-6.3-astra"],
  );
  assert.equal(publicCatalog.models.find(m => m.id === "gpt-6.3-astra")?.name, "GPT 6.3 Astra");
  assert.equal(publicCatalog.models.find(m => m.id === "gpt-6.3-astra")?.api, "openai-responses");

  // Explicit accountGroup filtering
  assert.deepEqual(
    buildModelsFromPricing(liveCatalog, undefined, { accountGroup: "default" }).models.map(m => m.id),
    ["deepseek-v4.1-flash"],
  );
  assert.deepEqual(
    buildModelsFromPricing(liveCatalog, undefined, { accountGroup: "core1" }).models.map(m => m.id),
    ["gemini-4-carbon", "gemini-4-neon", "gpt-6.3-astra"],
  );
  const neonCatalog = buildModelsFromPricing(liveCatalog, undefined, { accountGroup: "neon" });
  assert.deepEqual(
    neonCatalog.models.map(m => m.id),
    ["gemini-4-carbon", "gemini-4-neon", "gemini-4-neon1"],
  );
  assert.equal(neonCatalog.models.find(m => m.id === "gemini-4-neon1")?.name, "Gemini 4 Neon1");
  assert.equal(neonCatalog.models.find(m => m.id === "gemini-4-neon1")?.thinkingLevelMap?.xhigh, "xhigh");

  // Token-scoped /v1/models filtering includes models returned for that token (even neon-only)
  const tokenCatalog = buildModelsFromPricing(liveCatalog, undefined, { allowedModelIds: ["gemini-4-neon1", "gemini-4-neon"] });
  assert.deepEqual(tokenCatalog.models.map(m => m.id), ["gemini-4-neon", "gemini-4-neon1"]);
  assert.equal(isModelEnabledForFilter(liveCatalog[4]!, { allowedModelIds: ["gemini-4-neon1"] }), true);
  assert.equal(isModelEnabledForFilter(liveCatalog[0]!, { allowedModelIds: ["gemini-4-neon1"] }), false);

  // Fallback respects accountGroup and allowedModelIds
  assert.equal(getFallbackModelId("gemini-4-neon", liveCatalog, undefined, { group: "neon" }), "gemini-4-carbon");
  assert.equal(getFallbackModelId("deepseek-v4.1-flash", liveCatalog, undefined, { group: "default" }), null);
  assert.equal(
    getFallbackModelId("gemini-4-carbon", liveCatalog, undefined, undefined, { allowedModelIds: ["gemini-4-carbon", "gpt-6.3-astra"] }),
    "gpt-6.3-astra",
  );

  // fetchTokenModels + key-hashed cache
  const fetched = await fetchTokenModels("sk-neon-user", DEFAULT_AGENTROUTER_ORIGIN, async (url, init) => {
    assert.equal(String(url), `${DEFAULT_AGENTROUTER_ORIGIN}/v1/models`);
    assert.equal(new Headers(init?.headers).get("authorization"), "Bearer sk-neon-user");
    return Response.json({ object: "list", data: [{ id: "gemini-4-neon" }, { id: "gemini-4-neon1" }] });
  });
  assert.deepEqual(fetched, ["gemini-4-neon", "gemini-4-neon1"]);
  await saveCachedTokenModels("sk-neon-user", fetched!, home);
  assert.deepEqual(await loadCachedTokenModels("sk-neon-user", home), ["gemini-4-neon", "gemini-4-neon1"]);
  assert.equal(await loadCachedTokenModels("sk-other-user", home), null);

  // resolveModelFilter prefers live /v1/models, falls back to cache when offline
  const offlineFilter = await resolveModelFilter(
    { baseURL: DEFAULT_AGENTROUTER_ORIGIN },
    "sk-neon-user",
    home,
    async () => new Response(null, { status: 503 }),
    true,
  );
  assert.equal(offlineFilter.source, "token-cache");
  assert.deepEqual(offlineFilter.filter?.allowedModelIds, ["gemini-4-neon", "gemini-4-neon1"]);

  // manage("sync" / "pricing" / "group") end-to-end with /v1/models
  let reloadedIds: string[] = [];
  const mockFetch = async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/pricing")) return Response.json({ success: true, data: liveCatalog });
    if (url.endsWith("/v1/models")) return Response.json({ object: "list", data: [{ id: "deepseek-v4.1-flash" }] });
    return new Response(null, { status: 404 });
  };
  const syncReport = await manage("sync", undefined, {
    stateDirectory: home,
    getKey: async () => "sk-default-user",
    fetch: mockFetch,
    reloadModels: async specs => { reloadedIds = specs.map(s => s.id); },
  });
  assert.match(syncReport, /agentrouter\/deepseek-v4\.1-flash/);
  assert.deepEqual(reloadedIds, ["deepseek-v4.1-flash"]);

  const pricingReport = await manage("pricing", undefined, {
    stateDirectory: home,
    getKey: async () => "sk-default-user",
    fetch: mockFetch,
  });
  assert.match(pricingReport, /\[account token\]/);
  assert.match(pricingReport, /deepseek-v4\.1-flash/);
  assert.doesNotMatch(pricingReport, /gpt-6\.3-astra/);

  const groupNeonReport = await manage("group", "neon", {
    stateDirectory: home,
    getKey: async () => "sk-default-user",
    fetch: mockFetch,
    reloadModels: async specs => { reloadedIds = specs.map(s => s.id); },
  });
  assert.match(groupNeonReport, /Account group set to neon/);
  assert.deepEqual(reloadedIds, ["gemini-4-carbon", "gemini-4-neon", "gemini-4-neon1"]);

  const groupAllReport = await manage("group", "all", {
    stateDirectory: home,
    getKey: async () => "sk-default-user",
    fetch: mockFetch,
    reloadModels: async specs => { reloadedIds = specs.map(s => s.id); },
  });
  assert.match(groupAllReport, /Account group set to all/);
  assert.deepEqual(reloadedIds, ["deepseek-v4.1-flash", "gemini-4-carbon", "gemini-4-neon", "gpt-6.3-astra"]);

  const groupAutoReport = await manage("group", "auto", {
    stateDirectory: home,
    getKey: async () => "sk-default-user",
    fetch: mockFetch,
    reloadModels: async specs => { reloadedIds = specs.map(s => s.id); },
  });
  assert.match(groupAutoReport, /Account group reset to auto/);
  assert.deepEqual(reloadedIds, ["deepseek-v4.1-flash"]);

  await assert.rejects(manage("group", "bad group!"), /Invalid group name/);
});
