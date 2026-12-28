import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as wait } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const repository = fileURLToPath(new URL("../", import.meta.url));
const cli = join(repository, "dist", "cli.js");
const exec = promisify(execFile);
const home = await mkdtemp(join(tmpdir(), "opencode-agentrouter-smoke-"));
const password = "local-smoke-test-password";
const initialKey = "local-agentrouter-test";
const updatedKey = "local-agentrouter-updated";
const probePaths = ["/v1/responses", "/v1/chat/completions", "/v1/messages", "/v1beta/models/gemini-4-neon:generateContent"];
const requests = [];
let offline = false;
let catalog = [
  ["gpt-6.2-sol", "openai", ["default", "core"]],
  ["smoke-chat", "openai", ["default"]],
  ["smoke-messages", "anthropic", ["core"]],
  ["gemini-4-neon", "gemini", ["core", "svip"]],
];

const gateway = createServer(async (req, res) => {
  let body = "";
  for await (const chunk of req) body += chunk;
  const path = new URL(req.url, "http://localhost").pathname;
  const key = req.headers["x-api-key"] ?? req.headers["x-goog-api-key"] ?? req.headers.authorization?.replace(/^Bearer /, "");
  requests.push({ path, key, method: req.method, body: body ? JSON.parse(body) : undefined });
  res.setHeader("Content-Type", "application/json");
  if (path === "/api/pricing") {
    res.statusCode = offline ? 503 : 200;
    res.end(JSON.stringify({ success: !offline, data: catalog.map(([model_name, endpoint, enable_groups]) => ({
      model_name, supported_endpoint_types: [endpoint], model_ratio: 2, completion_ratio: 3, enable_groups,
    })) }));
  } else if (![initialKey, updatedKey].includes(key)) {
    res.writeHead(401).end('{}');
  } else if (path === "/v1/dashboard/billing/usage") {
    res.end(JSON.stringify({ total_usage: key === updatedKey ? 250000 : 125000 }));
  } else if (path === "/v1/chat/completions") {
    res.writeHead(402).end('{"message":"quota exhausted"}');
  } else if (path === "/v1/messages") {
    res.writeHead(403).end('{"message":"model not enabled"}');
  } else {
    res.writeHead(path === "/v1/responses" || path.startsWith("/v1beta/models/") ? 200 : 404).end('{}');
  }
});

async function fixture(name, baseURL) {
  const cwd = join(home, name);
  const env = {
    PATH: process.env.PATH,
    HOME: cwd,
    USERPROFILE: cwd,
    XDG_CONFIG_HOME: join(cwd, "config"),
    XDG_CACHE_HOME: join(cwd, "cache"),
    XDG_DATA_HOME: join(cwd, "data"),
    XDG_STATE_HOME: join(cwd, "state"),
  };
  const directory = join(env.XDG_CONFIG_HOME, "opencode");
  await mkdir(directory, { recursive: true });
  const settings = join(directory, "agentrouter.json");
  await writeFile(settings, JSON.stringify({ baseURL, minIntervalMs: 0, maxRetries: 1 }));
  await writeFile(join(cwd, "opencode.json"), JSON.stringify({ plugins: [repository] }));
  return { cwd, env, settings };
}

function checkProbes(firstRequest, key) {
  const probes = requests.slice(firstRequest).filter(req => req.method === "POST");
  assert.deepEqual(probes.map(req => req.path).sort(), [...probePaths].sort());
  for (const req of probes) {
    assert.equal(req.key, key);
    assert.equal(req.body.max_tokens ?? req.body.max_output_tokens ?? req.body.generationConfig?.maxOutputTokens, 16);
  }
}

const initialSpend = /Monthly spend: \$0\.2500/;
const updatedSpend = /Monthly spend: \$0\.5000/;
const pricing = /gpt-6\.2-sol \| \$4\.00 \| \$12\.00 \| \$0\.00 \| default\+ \| responses/;
const health = /gpt-6\.2-sol: READY \(HTTP 200\)[\s\S]*smoke-chat: QUOTA_EXHAUSTED \(HTTP 402\)[\s\S]*smoke-messages: NOT_IN_TOKEN \(HTTP 403\)[\s\S]*gemini-4-neon: READY \(HTTP 200\)/;

async function checkCli(baseURL) {
  const { cwd, env, settings } = await fixture("cli", baseURL);
  const run = (...args) => exec(process.execPath, [cli, ...args], { cwd, env, timeout: 10000 });
  const output = async (...args) => (await run(...args)).stdout;
  for (const flag of ["help", "--help"]) assert.match(await output(flag), /Usage: opencode-agentrouter/);
  assert.match(await output(), /API key: not configured/);
  await assert.rejects(run("check"), /No AgentRouter API key/);
  await assert.rejects(run("key"), /Provide a nonempty API key/);
  await assert.rejects(run("pacing", "-1"), /non-negative/);
  await assert.rejects(run("pacing", "5ms"), /non-negative/);
  await assert.rejects(run("pacing", "2.5"), /non-negative/);
  await assert.rejects(run("unknown"), /Unknown action/);
  assert.match(await output("key", initialKey), /API key saved/);
  assert.match(await output("set-key", updatedKey), /API key saved/);
  assert.match(await output("status"), updatedSpend);
  for (const action of ["pricing", "price", "models"]) assert.match(await output(action), pricing);
  for (const action of ["sync", "enable-models"]) {
    assert.match(await output(action), /refreshed from gateway[\s\S]*agentrouter\/smoke-messages[\s\S]*agentrouter\/gemini-4-neon/);
  }
  for (const action of ["check", "quota", "status-live"]) {
    const firstRequest = requests.length;
    assert.match(await output(action), health);
    checkProbes(firstRequest, updatedKey);
  }
  assert.match(await output("pacing"), /Current pacing: 0 ms/);
  assert.match(await output("pacing", "5"), /Pacing set to 5 ms/);
  assert.match(await output("throttle"), /Current pacing: 5 ms/);
  for (const action of ["order", "fix-order"]) assert.match(await output(action), /Pi cache-optimizer ordering has no OpenCode equivalent/);
  assert.deepEqual(JSON.parse(await readFile(settings, "utf8")), {
    baseURL, minIntervalMs: 5, maxRetries: 1, apiKey: updatedKey,
  });
  console.log("Standalone CLI: all documented actions and aliases passed");
}

async function checkOpenCode(baseURL) {
  const { cwd, env, settings } = await fixture("host", baseURL);
  const server = spawn("opencode", ["serve", "--hostname", "127.0.0.1", "--port", "0"], {
    cwd, env: { ...env, OPENCODE_SERVER_PASSWORD: password }, stdio: ["ignore", "pipe", "pipe"],
  });
  const closed = once(server, "close");
  const lines = createInterface({ input: server.stdout });
  let stderr = "";
  server.stderr.setEncoding("utf8").on("data", chunk => { stderr += chunk; });

  try {
    const signal = AbortSignal.timeout(10000);
    const [line] = await Promise.race([
      once(lines, "line", { signal }),
      closed.then(([code]) => { throw new Error(`OpenCode exited (${code}): ${stderr}`); }),
    ]);
    const url = line.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
    assert(url, `OpenCode did not report its URL: ${line}`);
    const authorization = `Basic ${Buffer.from(`opencode:${password}`).toString("base64")}`;
    async function api(path, body) {
      const response = await fetch(`${url}${path}`, {
        method: body === undefined ? "GET" : "POST",
        headers: { authorization, "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(10000),
      });
      const text = await response.text();
      assert(response.ok, `${path}: ${response.status} ${text}`);
      return text ? JSON.parse(text).data : undefined;
    }

    const commands = ["status", "pricing", "sync", "check", "group", "mirror", "fallback", "pacing", "key"].map(name => `agentrouter_${name}`).sort();
    for (let attempt = 0; ; attempt++) {
      const registered = await api("/api/command");
      const actual = registered.map(command => command.name)
        .filter(name => name.startsWith("agentrouter_")).sort();
      if (actual.length === commands.length || attempt === 49) {
        assert.deepEqual(actual, commands);
        break;
      }
      await wait(100);
    }

    const session = await api("/api/session", { title: "AgentRouter command smoke test" });
    const path = `/api/session/${session.id}`;
    const models = async () => (await api("/api/model")).filter(model => model.providerID === "agentrouter")
      .map(model => `${model.providerID}/${model.id}`).sort();
    const previous = new Set();
    async function slash(action, text = "", delivery) {
      await api(`${path}/command`, { name: `agentrouter_${action}`, text, delivery });
      const [inbox, history] = await Promise.all([api(`${path}/inbox`), api(`${path}/context`)]);
      const result = [...inbox, ...history].find(message => message.type === "synthetic" && !previous.has(message.id));
      assert(result, `No result from /agentrouter_${action}`);
      previous.add(result.id);
      const report = result.payload?.text ?? result.text;
      assert.equal(result.payload?.description ?? result.description, report, `Terminal reply from /agentrouter_${action}`);
      return report;
    }

    assert.match(await slash("status"), /API key: not configured/);
    await assert.rejects(slash("check"), /No AgentRouter API key/);
    await api("/api/integration/agentrouter/connect/key", { key: initialKey });
    assert.match(await slash("status"), initialSpend);
    assert.match(await slash("status", "", "queue"), initialSpend);
    assert.match(await slash("pricing"), pricing);
    const firstRequest = requests.length;
    assert.match(await slash("check"), health);
    checkProbes(firstRequest, initialKey);
    assert.match(await slash("pacing"), /Current pacing: 0 ms/);
    await assert.rejects(slash("pacing", "5ms"), /non-negative/);
    await assert.rejects(slash("key"), /Provide a nonempty API key/);
    assert.match(await slash("pacing", "5"), /Pacing set to 5 ms\. Applied to new requests\./);
    assert.match(await slash("pacing"), /Current pacing: 5 ms/);
    const keyReport = await slash("key", updatedKey);
    assert.match(keyReport, /Provider credentials reloaded/);
    assert(!keyReport.includes(updatedKey));
    assert.match(await slash("status"), updatedSpend);
    assert.deepEqual(JSON.parse(await readFile(settings, "utf8")), {
      baseURL, minIntervalMs: 5, maxRetries: 1, apiKey: updatedKey,
    });

    assert((await models()).includes("agentrouter/smoke-chat"));
    assert((await models()).includes("agentrouter/gemini-4-neon"));
    catalog = [["smoke-new", "openai-response", ["default"]]];
    assert.match(await slash("sync"), /refreshed from gateway\. Models reloaded\./);
    assert.deepEqual(await models(), ["agentrouter/smoke-new"]);

    offline = true;
    assert.match(await slash("sync"), /loaded from cache\. Models reloaded\./);
    assert.match(await slash("pricing"), /cached pricing[\s\S]*smoke-new/);
    assert.deepEqual(await models(), ["agentrouter/smoke-new"]);

    offline = false;
    catalog = [["smoke-repriced", "anthropic", ["core"]]];
    assert.match(await slash("pricing"), /live pricing[\s\S]*smoke-repriced/);
    assert.deepEqual(await models(), ["agentrouter/smoke-repriced"]);

    assert.match(await slash("group", "core"), /Account group set to core/);
    assert.match(await slash("group", "auto"), /Account group reset to auto/);
    assert.match(await slash("fallback", "deepseek-v4.1-flash"), /Fallback model set to deepseek-v4\.1-flash/);
    assert.match(await slash("fallback", "auto"), /Fallback model reset to automatic/);
    assert.match(await slash("mirror", "ps"), /https:\/\/ps\.air-outer\.com/);
    assert.match(await slash("mirror", baseURL), new RegExp(baseURL.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
    console.log("OpenCode: all nine slash commands passed through the session API");
  } finally {
    lines.close();
    server.kill();
    await closed;
  }
}

try {
  gateway.listen(0, "127.0.0.1");
  await once(gateway, "listening");
  const baseURL = `http://127.0.0.1:${gateway.address().port}`;
  await checkCli(baseURL);
  await checkOpenCode(baseURL);
} finally {
  gateway.close();
  await rm(home, { recursive: true, force: true });
}
