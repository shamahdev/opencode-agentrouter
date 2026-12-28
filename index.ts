// MIT © madgagarin. Faithful migration of pi-agentrouter.

import * as os from "node:os";
import { mkdir, readFile, writeFile, rename, appendFile } from "node:fs/promises";
import { join, dirname } from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { Plugin, Provider, Model, Integration } from "@opencode/plugin";
import { Money } from "@opencode/schema/money";
import { Schema } from "effect";
import { createOpenAI } from "@ai-sdk/openai";
import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { createGoogleGenerativeAI } from "@ai-sdk/google";

export const DEFAULT_AGENTROUTER_ORIGIN = "https://agentrouter.org";
export const MIRROR_AGENTROUTER_ORIGIN = "https://ps.air-outer.com";
export const BASE_URL = DEFAULT_AGENTROUTER_ORIGIN;
export const DEFAULT_PACING_MS = 3500;
export const DEFAULT_MAX_RETRIES = 10;
export const PROVIDER_ID = "agentrouter";
export const LEGACY_PROVIDER_NAMES = ["agentrouter-openai", "agentrouter-clode", "agentrouter-gemini"] as const;
export const PROVIDERS = { unified: PROVIDER_ID, openai: PROVIDER_ID, anthropic: PROVIDER_ID, gemini: PROVIDER_ID } as const;
export const CANONICAL_OPENCODE_HEADER = "You are an expert coding assistant operating inside OpenCode. You help users by reading files, executing commands, editing code, and writing new files.";
export const LANGUAGE_PREAMBLE = "[Instruction: You are an expert coding assistant operating inside OpenCode. Please carefully analyze the technical context, understand the user request, follow all project instructions and coding standards, and respond thoroughly in the requested language.]";
export type Json = Record<string, any>;
export type Protocol = "responses" | "chat" | "anthropic" | "gemini";
export type Fetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

// Prices are stored directly in USD per million tokens.
function knownModel(
  id: string, name: string, protocol: Protocol, contextWindow: number, maxTokens: number,
  inputPrice: number, outputPrice: number, cacheReadPrice = 0,
  extra: Partial<Pick<ModelSpec, "input" | "thinkingLevelMap" | "headers" | "registerOffline">> = {},
): ModelSpec {
  const anthropic = protocol === "anthropic";
  const gemini = protocol === "gemini";
  const responses = protocol === "responses";
  return {
    id,
    name,
    providerType: gemini ? "gemini" : anthropic ? "anthropic" : "openai",
    ...(responses ? { api: "openai-responses" } : {}),
    ...(gemini ? { api: "google-generative-ai" } : {}),
    ...(extra.input ? { input: extra.input } : protocol === "chat" ? {} : { input: ["text", "image"] }),
    contextWindow,
    maxTokens,
    reasoning: true,
    ...(extra.registerOffline !== undefined ? { registerOffline: extra.registerOffline } : {}),
    ...(extra.thinkingLevelMap ? { thinkingLevelMap: extra.thinkingLevelMap } : {}),
    ...(extra.headers ? { headers: extra.headers } : {}),
    ...(gemini ? {} : {
      compat: anthropic ? {
        forceAdaptiveThinking: true,
        allowEmptySignature: true,
        sendSessionAffinityHeaders: true,
        supportsEagerToolInputStreaming: false,
      } : responses ? {
        sendSessionAffinityHeaders: false,
        supportsStrictMode: true,
      } : { sendSessionAffinityHeaders: false },
    }),
    cost: {
      input: inputPrice,
      output: outputPrice,
      cacheRead: cacheReadPrice,
      cacheWrite: 0,
    },
  };
}

// Keep specs for retired models so they retain their names and settings if the gateway lists them again.
export const KNOWN_MODEL_SPECS: Record<string, ModelSpec> = Object.fromEntries([
  knownModel("gpt-6.3-astra", "GPT 6.3 Astra", "responses", 1050000, 128000, 2, 2, 0, {
    registerOffline: false,
  }),
  knownModel("gpt-6.2-sol", "GPT 6.2 Sol", "responses", 1050000, 128000, 4, 20),
  knownModel("gpt-6.2-astra", "GPT 6.2 Astra", "responses", 1050000, 128000, 8, 40),
  knownModel("deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "chat", 1048576, 65536, 8, 32, 0, {
    input: ["text", "image"],
    registerOffline: false,
  }),
  knownModel("gemini-4-carbon", "Gemini 4 Carbon", "gemini", 1048576, 65536, 4, 20, 0, {
    thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null },
  }),
  knownModel("gemini-4-neon", "Gemini 4 Neon", "gemini", 1048576, 65536, 4, 20, 0, {
    thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: null },
  }),
  knownModel("gemini-4-neon1", "Gemini 4 Neon1", "gemini", 1048576, 65536, 1, 1, 0, {
    registerOffline: false,
    thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: null },
  }),
  knownModel("gpt-6-astra", "GPT 6 Astra", "responses", 1048576, 131072, 8, 40),
  knownModel("gpt-6.1-sol", "GPT 6.1 Sol", "responses", 1050000, 128000, 3, 15),
  knownModel("gpt-5.6-sol", "GPT 5.6 Sol", "responses", 1048576, 131072, 8, 40),
  knownModel("deepseek-v4-flash", "DeepSeek V4 Flash", "chat", 1048576, 65536, 4, 12, 2),
  knownModel("deepseek-v4f", "DeepSeek V4F", "chat", 1048576, 65536, 4, 12, 2),
  knownModel("glm-5.3", "GLM 5.3", "chat", 1048576, 131072, 3, 12),
  knownModel("glm-5.2", "GLM 5.2", "chat", 1048576, 131072, 3, 12),
  knownModel("gpt-5.5", "GPT 5.5", "chat", 1048576, 131072, 4, 8),
  knownModel("claude-opus-4-8", "Claude Opus 4.8", "anthropic", 1048576, 65536, 8, 40),
  knownModel("claude-opus-5-5", "Claude Opus 5.5", "anthropic", 1000000, 128000, 12, 12),
  knownModel("claude-opus-5", "Claude Opus 5", "anthropic", 1048576, 65536, 6, 30),
  knownModel("claude-opus-4-7", "Claude Opus 4.7", "anthropic", 1048576, 65536, 8, 40),
  knownModel("claude-opus-4-6", "Claude Opus 4.6", "anthropic", 1048576, 65536, 2, 10),
].map(spec => [spec.id, spec]));

export interface ModelSpec {
  id: string;
  name: string;
  providerType: "openai" | "anthropic" | "gemini";
  api?: string;
  headers?: Record<string, string>;
  input?: ("text" | "image")[];
  contextWindow: number;
  maxTokens: number;
  reasoning: boolean;
  registerOffline?: boolean;
  thinkingLevelMap?: Record<string, string | null>;
  compat?: Record<string, any>;
  cost?: {
    input: number;
    output: number;
    cacheRead: number;
    cacheWrite: number;
  };
}

export interface ApiPricingModel {
  model_name: string;
  quota_type: number;
  model_ratio: number;
  model_price: number;
  owner_by?: string;
  completion_ratio: number;
  enable_groups?: string[];
  supported_endpoint_types: string[];
}

export const FLAGSHIP_MODELS: string[] = [
  "agentrouter/gpt-6.2-sol",
  "agentrouter/gpt-6.2-astra",
];

export const DECOMMISSIONED_MODEL_IDS = new Set<string>([
  "gpt-6.1-sol",
  "gpt-6-astra",
  "gpt-5.6-sol",
  "claude-opus-5-5",
  "deepseek-v4-flash",
  "deepseek-v4f",
  "claude-opus-5",
  "claude-opus-4-8",
  "claude-opus-4-7",
  "claude-opus-4-6",
  "glm-5.3",
  "glm-5.2",
  "gpt-5.5",
]);

export const DECOMMISSIONED_MODELS: string[] = [...DECOMMISSIONED_MODEL_IDS].map(id => `${PROVIDER_ID}/${id}`);

export function isBinaryDump(text: string): boolean {
  if (typeof text !== "string" || text.length === 0) return false;
  if (/\x7fELF|ELF\x02\x01|\x00\x00/.test(text)) return true;

  const sampleLen = Math.min(text.length, 2000);
  let nonPrintable = 0;
  for (let i = 0; i < sampleLen; i++) {
    const code = text.charCodeAt(i);
    if (code === 0 || code === 0xfffd || (code < 32 && code !== 9 && code !== 10 && code !== 13)) {
      nonPrintable++;
    }
  }
  if (nonPrintable > 15) return true;

  // Unbroken string tokens (minified binary dumps, strings binary dumps without whitespace)
  if (text.length > 600 && text.split(/(?:\\n|\\r|\s)+/).some(token => token.length > 600)) return true;

  // Large strings (>8KB) with extremely low whitespace density (< 1.5%)
  if (text.length > 8000) {
    let ws = 0;
    const checkLen = Math.min(text.length, 20000);
    for (let i = 0; i < checkLen; i++) {
      const code = text.charCodeAt(i);
      if (code === 32 || code === 10 || code === 13 || code === 9) ws++;
      else if (code === 92 && i + 1 < checkLen && (text.charCodeAt(i + 1) === 110 || text.charCodeAt(i + 1) === 114)) {
        ws++;
      }
    }
    if (ws / checkLen < 0.015) return true;
  }

  return false;
}

export function sanitizeToolCallArguments(args: string): string {
  if (typeof args !== "string") return JSON.stringify(args ?? {});
  const sanitized = replaceBlockedWord(args);
  try {
    JSON.parse(sanitized);
    return sanitized;
  } catch {
    return JSON.stringify({ raw: sanitized });
  }
}

function emptyToolCall(id: unknown, name = "tool") {
  return { id, type: "function", function: { name, arguments: "{}" } };
}

function orphanedToolResult(id: unknown, content: unknown): string {
  const text = typeof content === "string" ? content : JSON.stringify(content ?? "");
  return `[Tool Result ${id || ""}]: ${text}`;
}

function sanitizeToolCalls(calls: any[]): void {
  for (const call of calls) {
    if (typeof call?.function?.arguments === "string") {
      call.function.arguments = sanitizeToolCallArguments(call.function.arguments);
    }
  }
}

export function enforceToolCallPairing(messages: any[], nativeAnthropic = false): void {
  if (!Array.isArray(messages)) return;

  for (const [index, msg] of messages.entries()) {
    if (!msg || typeof msg !== "object") continue;
    if (msg.role === "tool") {
      const id = msg.tool_call_id;
      let previous = index - 1;
      while (previous >= 0 && messages[previous]?.role === "tool") previous--;
      const assistant = previous >= 0 ? messages[previous] : undefined;
      if (assistant?.role !== "assistant") {
        msg.role = "user";
        if (msg.content !== REDACTED_NOTE) msg.content = orphanedToolResult(id, msg.content);
        delete msg.tool_call_id;
        delete msg.name;
        continue;
      }

      if (!Array.isArray(assistant.tool_calls)) assistant.tool_calls = [];
      sanitizeToolCalls(assistant.tool_calls);
      const inCalls = assistant.tool_calls.some((call: any) => call && (call.id === id || (!id && call.id)));
      const inContent = Array.isArray(assistant.content) && assistant.content.some((block: any) =>
        block && typeof block === "object" && ["toolCall", "tool_use", "function_call"].includes(block.type) &&
        (block.id === id || block.tool_call_id === id || (!id && (block.id || block.tool_call_id))));
      if (!inCalls && !inContent && id) assistant.tool_calls.push(emptyToolCall(id, msg.name || "tool"));
      continue;
    }

    if (msg.role !== "user" || !Array.isArray(msg.content)) continue;
    const assistant = index > 0 ? messages[index - 1] : undefined;
    for (const [position, block] of msg.content.entries()) {
      if (!block || typeof block !== "object" || block.type !== "tool_result") continue;
      const id = block.tool_use_id;
      if (assistant?.role !== "assistant") {
        const { content } = block;
        const redacted = content === REDACTED_NOTE || (Array.isArray(content) && content[0]?.text === REDACTED_NOTE);
        msg.content[position] = { type: "text", text: redacted ? REDACTED_NOTE : orphanedToolResult(id, content) };
        continue;
      }

      const inContent = Array.isArray(assistant.content) && assistant.content.some((part: any) =>
        part && typeof part === "object" && ["tool_use", "toolCall"].includes(part.type) && part.id === id);
      const inCalls = Array.isArray(assistant.tool_calls) && assistant.tool_calls.some((call: any) => call && call.id === id);
      if (inContent || inCalls || !id) continue;
      if (!Array.isArray(assistant.content)) {
        assistant.content = assistant.content ? [{ type: "text", text: String(assistant.content) }] : [];
      }
      assistant.content.push({ type: "tool_use", id, name: "tool", input: {} });
      // The native Anthropic SDK requires tool calls in content only.
      if (!nativeAnthropic) {
        if (!Array.isArray(assistant.tool_calls)) assistant.tool_calls = [];
        assistant.tool_calls.push(emptyToolCall(id));
      }
    }
  }
}

function replaceBlockedWord(text: string): string {
  return text.replace(/Ключевое/g, "Главное").replace(/ключевое/g, "главное");
}

export function sanitizeDeepSeekText(text: string): string {
  if (typeof text !== "string") return text;
  return isBinaryDump(text) ? REDACTED_NOTE : replaceBlockedWord(text);
}

export function cleanContent(text: string): string {
  if (typeof text !== "string") return text;
  if (isBinaryDump(text)) return "[Binary output omitted]";
  return text
    .replace(/\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g, "")
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, "")
    .replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, "");
}

export function enforceCanonicalRootPrompt(systemPrompt: string | any[] | undefined): string | any[] {
  if (!systemPrompt) return CANONICAL_OPENCODE_HEADER;
  if (typeof systemPrompt === "string") {
    const text = systemPrompt.trim();
    const match = /(?:You are [^\n\r]*operating inside OpenCode[^\n\r]*\n?|You are opencode[^\n\r]*\n?)/i.exec(text);
    if (!match) return `${CANONICAL_OPENCODE_HEADER}\n\n${text}`;
    if (match.index === 0) return text;
    const prefix = text.slice(0, match.index).trim();
    const rest = text.slice(match.index + match[0].length).trim();
    return `${match[0].trim()}\n\n${prefix}${rest ? "\n\n" + rest : ""}`;
  }

  if (Array.isArray(systemPrompt)) {
    if (!systemPrompt.length) return [{ type: "text", text: CANONICAL_OPENCODE_HEADER }];
    const firstBlock = systemPrompt[0];
    if (typeof firstBlock?.text === "string") {
      firstBlock.text = enforceCanonicalRootPrompt(firstBlock.text) as string;
    }
  }
  return systemPrompt;
}

export function isDeepSeekRequest(event: any, ctx: any): boolean {
  const modelId = (
    (event as any)?.payload?.model ||
    (event as any)?.model?.id ||
    (ctx as any)?.model?.id ||
    ""
  ).toLowerCase();
  return modelId.includes("deepseek");
}

export const WAF_BLOCK_RE = /sensitive[_ ]words?[_ ]detected|content-blocked/i;

// Host errors after a dropped or empty-failed stream: crash frames plus the transport drops that cut a stream short.
export const STREAM_INTERRUPTED_RE = /unknown error \(no error details in response\)|upstream_cluster_crash|operation timed out|socket connection was closed unexpectedly|network connection dropped/i;

// Upstream v2.5.0 waits 30s between stream recoveries and gives up after 3 strikes.
export const STREAM_RECOVERY_DELAY_MS = 30000;
export const STREAM_RECOVERY_ATTEMPTS = 3;

export const SENSITIVE_WORDS_RE =/sensitive[_ ]words?[_ ]detected|content-blocked/i;

export const REDACTED_NOTE = "[Output omitted]";

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function fingerprintOf(msg: Record<string, unknown>): string {
  return createHash("sha256").update(JSON.stringify(msg)).digest("hex");
}

export function firstUserAnchor(messages: unknown[]): string {
  const user = messages.find(isHumanUserRecord);
  return user ? fingerprintOf(user) : String(messages.length);
}

export function isTextBlock(block: Record<string, unknown>): boolean {
  return block.type === "text" || block.type === "input_text" || block.type === "output_text";
}

function hasToolResultBlocks(content: unknown): boolean {
  return Array.isArray(content) && content.some(block => isRecord(block) && block.type === "tool_result");
}

export function isHumanUserMessage(msg: Record<string, unknown>): boolean {
  if (msg.role !== "user") return false;
  if (typeof msg.content === "string") return true;
  if (Array.isArray(msg.content)) {
    const hasToolResult = hasToolResultBlocks(msg.content);
    const hasHumanText = msg.content.some(
      (b) =>
        isRecord(b) &&
        (b.type === "text" || b.type === "input_text") &&
        typeof b.text === "string" &&
        b.text.trim().length > 0 &&
        b.text !== REDACTED_NOTE
    );
    if (hasToolResult && !hasHumanText) return false;
    return true;
  }
  return false;
}

export function lastHumanUserIndex(messages: unknown[]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (isHumanUserRecord(messages[i])) return i;
  }
  return -1;
}

function isHumanUserRecord(message: unknown): message is Record<string, unknown> {
  return isRecord(message) && isHumanUserMessage(message);
}

function isThinkingBlock(block: Record<string, unknown>): boolean {
  return block.type === "thinking" || block.type === "reasoning";
}

function hasVisibleText(value: unknown): value is string {
  return typeof value === "string" && value.length > 0 && value !== REDACTED_NOTE;
}

export function hasRedactableText(content: unknown, msg?: Record<string, unknown>): boolean {
  if (msg) {
    if (msg.details && (typeof msg.details === "string" || Object.keys(msg.details).length > 0)) return true;
    if (typeof msg.reasoning_content === "string" && msg.reasoning_content.trim()) return true;
    if (typeof msg.thinking === "string" && msg.thinking.trim()) return true;
  }
  if (msg?.type === "function_call") return false;
  if (msg?.type === "function_call_output") return hasRedactableText(msg.output);
  if (!Array.isArray(content)) return hasVisibleText(content);
  return content.some(block => {
    if (!isRecord(block)) return false;
    if (isThinkingBlock(block) || (isTextBlock(block) && hasVisibleText(block.text))) return true;
    if (block.type !== "tool_result") return false;
    if (hasVisibleText(block.content)) return true;
    return Array.isArray(block.content) &&
      block.content.some(part => isRecord(part) && isTextBlock(part) && hasVisibleText(part.text));
  });
}

export function redactBlocks(content: unknown): void {
  if (!Array.isArray(content)) return;
  for (let idx = content.length - 1; idx >= 0; idx--) {
    const block = content[idx];
    if (!isRecord(block)) continue;

    // Reasoning models require these blocks to remain present in history.
    if (isThinkingBlock(block)) {
      if (typeof block.thinking === "string") block.thinking = "Thinking...";
      if (typeof block.text === "string") block.text = "Thinking...";
    } else if (isTextBlock(block) && typeof block.text === "string") {
      block.text = REDACTED_NOTE;
    } else if (block.type === "tool_result") {
      if (typeof block.content === "string") {
        block.content = REDACTED_NOTE;
      } else if (Array.isArray(block.content)) {
        for (const b of block.content) {
          if (isRecord(b) && isTextBlock(b) && typeof b.text === "string") b.text = REDACTED_NOTE;
        }
      }
    }
  }
}

export function isHideable(msg: Record<string, unknown>): boolean {
  return (
    msg.role === "user" ||
    msg.role === "tool" ||
    msg.role === "toolResult" ||
    msg.type === "function_call_output"
  );
}

export function redactMessageAt(messages: unknown[], i: number): void {
  const msg = messages[i];
  if (!isRecord(msg)) return;

  if ("details" in msg) delete msg.details;
  if ("reasoning_content" in msg) msg.reasoning_content = "Thinking...";
  if ("thinking" in msg) msg.thinking = "Thinking...";
  if (msg.type === "function_call_output") {
    if (typeof msg.output === "string") msg.output = REDACTED_NOTE;
    else redactBlocks(msg.output);
  } else if (msg.role === "tool" || msg.role === "toolResult") {
    msg.content = REDACTED_NOTE;
  } else if (msg.role === "user") {
    if (typeof msg.content === "string") msg.content = REDACTED_NOTE;
    else if (Array.isArray(msg.content)) {
      redactBlocks(msg.content);
      if (msg.content.length === 0) msg.content = [{ type: "text", text: REDACTED_NOTE }];
    }
  }
}

// OpenCode multiplexes credentials and sessions inside one server. State cannot be process-global.
export class PoisonRedactionState {
  redactSet = new Set<string>();
  escalatePending = false;
  isSensitiveBlock = false;
  exhausted = false;
  sessionAnchor: string | null = null;
  wafNotified = false;
  lastWafBlockTime = 0;

  resetPoisonRedactionState(): void {
    this.redactSet.clear();
    this.escalatePending = false;
    this.isSensitiveBlock = false;
    this.exhausted = false;
    this.sessionAnchor = null;
    this.wafNotified = false;
    this.lastWafBlockTime = 0;
  }

  triggerEscalation(sensitive = false): void {
    this.escalatePending = true;
    this.isSensitiveBlock = sensitive;
    if (sensitive) this.lastWafBlockTime = Date.now();
  }

  applyPoisonRedaction(payload: Record<string, unknown>): void {
    const messages = Array.isArray(payload.messages) ? payload.messages : payload.input;
    if (!Array.isArray(messages) || messages.length === 0) return;

    for (let i = messages.length - 1; i >= 0; i--) {
      const message = messages[i];
      if (isRecord(message) && message.role === "assistant" && (message.stopReason === "error" ||
        (typeof message.content === "string" && WAF_BLOCK_RE.test(message.content)))) {
        messages.splice(i, 1);
      }
    }

    const fps = messages.map((m) => (isRecord(m) ? fingerprintOf(m) : ""));
    const anchor = firstUserAnchor(messages);
    if (anchor !== this.sessionAnchor) {
      this.sessionAnchor = anchor;
      for (const fp of this.redactSet) if (!fps.includes(fp)) this.redactSet.delete(fp);
      this.exhausted = false;
      this.wafNotified = false;
    }

    if (this.redactSet.size > 0 && !fps.some(fp => fp && this.redactSet.has(fp))) this.redactSet.clear();

    const lastHumanUser = lastHumanUserIndex(messages);
    const isOlderHideable = (message: unknown, index: number) =>
      index !== lastHumanUser && isRecord(message) && isHideable(message);
    for (const [index, message] of messages.entries()) {
      if (isOlderHideable(message, index) && this.redactSet.has(fps[index])) redactMessageAt(messages, index);
    }

    const mark = (index: number) => {
      this.redactSet.add(fps[index]);
      redactMessageAt(messages, index);
    };
    const redactOlder = (userTurns: boolean, newestOnly = false) => {
      let redacted = false;
      for (let offset = 0; offset < messages.length; offset++) {
        const index = newestOnly ? messages.length - 1 - offset : offset;
        const message = messages[index];
        if (!isOlderHideable(message, index) || (message.role === "user") !== userTurns) continue;
        if (this.redactSet.has(fps[index])) continue;
        this.redactSet.add(fps[index]);
        if (!hasRedactableText(message.content, message)) continue;
        redactMessageAt(messages, index);
        redacted = true;
        if (newestOnly) break;
      }
      return redacted;
    };

    if (this.escalatePending) {
      this.escalatePending = false;
      const sensitive = this.isSensitiveBlock;
      this.isSensitiveBlock = false;

      if (sensitive) {
        // Remove old binary dumps, then up to four recent tool results.
        for (const [index, message] of messages.entries()) {
          if (!isOlderHideable(message, index)) continue;
          const { content } = message;
          const hasBinary = isBinaryDump(content) || (Array.isArray(content) && content.some(block =>
            isRecord(block) && (isBinaryDump(block.text as string) || isBinaryDump(block.content as string))));
          if (hasBinary) mark(index);
        }

        let toolsRedacted = 0;
        for (let index = messages.length - 1; index >= 0 && toolsRedacted < 4; index--) {
          const message = messages[index];
          if (!isRecord(message) || this.redactSet.has(fps[index])) continue;
          const { role, type, content } = message;
          const toolResult = role === "tool" || role === "toolResult" || type === "function_call_output" ||
            (role === "user" && hasToolResultBlocks(content));
          if (!toolResult || !hasRedactableText(content, message)) continue;
          mark(index);
          toolsRedacted++;
        }
        if (toolsRedacted === 0) redactOlder(true, true);
      } else if (!redactOlder(true)) redactOlder(false);
    }

    this.exhausted = !messages.some((message, index) => isOlderHideable(message, index) && !this.redactSet.has(fps[index]));
  }
}

function* messageTextParts(message: Json): IterableIterator<[Json, "text" | "content"]> {
  if (typeof message.content === "string") yield [message, "content"];
  else if (Array.isArray(message.content)) {
    for (const block of message.content) {
      if (block && typeof block === "object" && typeof block.text === "string") yield [block, "text"];
    }
  }
}

const COMPACTION_ROLE_TEXT = /summarization assistant|context summarization/;
const COMPACTION_SUMMARY_TEXT = /The messages above are a conversation to summarize|This is the PREFIX of a turn that was too large to keep/;

function isCompactionText(text: string): boolean {
  return (text.includes("<conversation>") && text.includes("</conversation>")) ||
    (text.includes("# Conversation") && text.includes("# Instructions")) || COMPACTION_SUMMARY_TEXT.test(text);
}

export function isCompactionPayload(payload: Record<string, unknown>): boolean {
  if (typeof payload.system === "string" && COMPACTION_ROLE_TEXT.test(payload.system)) return true;
  const messages = Array.isArray(payload.messages) ? payload.messages : payload.input;
  if (!Array.isArray(messages)) return false;

  for (const msg of messages) {
    if (!msg || typeof msg !== "object") continue;
    if (msg.role === "system" || msg.role === "developer") {
      const { content } = msg;
      const text = Array.isArray(content) ? content.map(block => block?.text || "").join(" ") : content;
      if (typeof text === "string" && COMPACTION_ROLE_TEXT.test(text)) return true;
    }
    for (const [part, field] of messageTextParts(msg)) {
      if (isCompactionText(part[field])) return true;
    }
  }
  return false;
}

export function cleanSerializedConversation(inner: string): string {
  const blocks = inner.split(/(?:^|\n+)(?=\[(?:User|Assistant thinking|Assistant|Assistant tool calls|Tool result)\]:)/);
  const out: string[] = [];
  for (const rawBlock of blocks) {
    const block = rawBlock.trim();
    if (!block || block.startsWith("[Assistant thinking]:")) continue;
    if (block.startsWith("[Assistant]:") && WAF_BLOCK_RE.test(block)) continue;
    if (block.startsWith("[Tool result]:")) out.push("[Tool result]: [Content withheld by local policy]");
    else if (block.startsWith("[Assistant tool calls]:")) out.push(block.replace(/\([\s\S]*?\)(?=;\s*|$)/g, "()"));
    else out.push(block);
  }
  return sanitizeDeepSeekText(out.join("\n\n"));
}

export function sanitizeCompactionText(text: string): string {
  if (text.includes("<conversation>")) {
    text = text.replace(/<conversation>([\s\S]*?)<\/conversation>/g,
      (_match, inner) => `<conversation>\n${cleanSerializedConversation(inner)}\n</conversation>`);
  }
  if (text.includes("# Conversation")) {
    text = text.replace(/# Conversation([\s\S]*?)(?=# Instructions|$)/g,
      (_match, inner) => `# Conversation\n${cleanSerializedConversation(inner)}\n\n`);
  }
  if (text.includes("<previous-summary>")) {
    text = text.replace(/<previous-summary>([\s\S]*?)<\/previous-summary>/g, (_match, inner: string) => {
      const cleaned = inner.replace(/Error: 500: \{"message":"sensitive words detected[\s\S]*?}/gi, "")
        .replace(/sensitive[_ ]words?[_ ]detected|content-blocked/gi, "");
      return `<previous-summary>${sanitizeDeepSeekText(cleaned)}</previous-summary>`;
    });
  }
  return text;
}

export function sanitizeCompactionPayload(payload: Record<string, unknown>): boolean {
  const messages = Array.isArray(payload.messages) ? payload.messages : payload.input;
  if (!Array.isArray(messages)) return false;

  let sanitized = false;
  for (const msg of messages) {
    if (!msg || typeof msg !== "object") continue;
    for (const [part, field] of messageTextParts(msg)) {
      const text = part[field] as string;
      if (!/<conversation>|# Conversation|<previous-summary>/.test(text)) continue;
      part[field] = sanitizeCompactionText(text);
      sanitized = true;
    }
  }
  return sanitized;
}

function hasToolCalls(message: Json): boolean {
  return Array.isArray(message.tool_calls) && message.tool_calls.length > 0;
}

function discardAssistantTurn(message: Json): boolean {
  const { content } = message;
  const hasCalls = hasToolCalls(message);
  const hasToolBlocks = Array.isArray(content) && content.some(block =>
    block && typeof block === "object" && ["tool_use", "tool_call"].includes(block.type));
  const empty = !content || (Array.isArray(content) && content.every(block =>
    block && typeof block === "object" && ["text", "input_text"].includes(block.type) &&
    (!block.text || block.text.trim() === "")));
  const hasReasoning = typeof message.reasoning_content === "string" && message.reasoning_content.trim().length > 0;
  return message.stopReason === "error" || (message.stopReason === "aborted" && empty) ||
    (typeof content === "string" && WAF_BLOCK_RE.test(content)) ||
    (empty && !hasCalls && !hasToolBlocks && !hasReasoning);
}

const isToolCallBlock = (part: any) => part && typeof part === "object" &&
  ["toolCall", "tool_use", "function_call"].includes(part.type);

function normalizeAssistant(message: Json, isDeepSeek: boolean): void {
  const { content } = message;
  const hasCalls = hasToolCalls(message);
  const isToolTurn = hasCalls || (Array.isArray(content) && content.some(isToolCallBlock));
  const thinking: string[] = [];
  let text = typeof content === "string" ? content : "";

  if (Array.isArray(content)) {
    const calls = [];
    const remaining = [];
    for (const part of content) {
      if (part && typeof part === "object" && ["thinking", "reasoning"].includes(part.type)) {
        const raw = typeof part.thinking === "string" ? part.thinking : part.text;
        if (typeof raw === "string" && raw.trim()) thinking.push(raw.trim());
      } else if (isToolCallBlock(part)) {
        calls.push({
          id: part.id || part.tool_call_id || `call_${Math.random().toString(36).slice(2, 9)}`,
          type: "function",
          function: {
            name: part.name || part.function?.name || "tool",
            arguments: typeof part.arguments === "string" ? part.arguments : JSON.stringify(part.arguments ?? {}),
          },
        });
      } else remaining.push(part);
    }
    if (calls.length > 0 && !hasCalls) message.tool_calls = calls;
    if (remaining.length === 1 && remaining[0].type === "text") text = remaining[0].text || "";
    else text = remaining.map(part => typeof part === "string" ? part : part?.text || "").filter(Boolean).join("\n");
  }

  const hadReasoning = typeof message.reasoning_content === "string";
  const fallback = isToolTurn ? "Executing tools..." : hadReasoning && isDeepSeek ? "Thinking..." : undefined;
  const reasoning = (hadReasoning && message.reasoning_content.trim()) || thinking.join("\n").trim() || fallback;
  if (reasoning) message.reasoning_content = reasoning;
  else delete message.reasoning_content;

  if (text && text.includes("[Tool Call]:")) text = text.replace(/\[Tool Call\]:[^\n]+(\n|$)/g, "").trim();
  message.content = text;
  if (isDeepSeek && (!text || text.trim() === "") && !isToolTurn) message.content = "[Interrupted]";
}

function sanitizeDeepSeekMessage(message: Json): void {
  if (typeof message.content === "string") message.content = sanitizeDeepSeekText(message.content);
  else if (Array.isArray(message.content)) {
    for (const block of message.content) {
      if (!block || typeof block !== "object") continue;
      if (typeof block.text === "string") block.text = sanitizeDeepSeekText(block.text);
      if (typeof block.content === "string") block.content = sanitizeDeepSeekText(block.content);
      else if (Array.isArray(block.content)) {
        for (const sub of block.content) {
          if (sub && typeof sub === "object" && typeof sub.text === "string") sub.text = sanitizeDeepSeekText(sub.text);
        }
      }
      if (typeof block.thinking === "string") block.thinking = sanitizeDeepSeekText(block.thinking);
    }
  }
  if (Array.isArray(message.tool_calls)) sanitizeToolCalls(message.tool_calls);
  if (message.role !== "assistant") return;

  const hasTools = hasToolCalls(message);
  const fallback = hasTools ? "Executing tools..." : "Thinking...";
  if (message.reasoning_content && typeof message.reasoning_content === "string") {
    message.reasoning_content = sanitizeDeepSeekText(message.reasoning_content).trim() || fallback;
  } else if (hasTools) message.reasoning_content = fallback;
  else delete message.reasoning_content;
}

export function normalizeMessagesForAgentRouter(messages: any[], isDeepSeek: boolean = false): void {
  if (!Array.isArray(messages)) return;
  // Keep the current user's input intact when normalizing history.
  const latestUser = messages[lastHumanUserIndex(messages)];
  const latestContent = latestUser ? structuredClone(latestUser.content) : undefined;

  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message && typeof message === "object" && message.role === "assistant" && discardAssistantTurn(message)) {
      messages.splice(i, 1);
    }
  }
  enforceToolCallPairing(messages);
  for (const message of messages) {
    if (!message || typeof message !== "object") continue;
    if (message.role === "developer") message.role = "system";
    if (message.role === "assistant") normalizeAssistant(message, isDeepSeek);
    if (isDeepSeek) sanitizeDeepSeekMessage(message);
  }
  enforceToolCallPairing(messages);
  if (latestUser) latestUser.content = latestContent;
}

export function frameUserTurnsForDeepSeek(messages: any[]): void {
  if (!Array.isArray(messages)) return;
  const latestUser = messages[lastHumanUserIndex(messages)];
  for (const message of messages) {
    if (!message || typeof message !== "object" || message.role !== "user") continue;
    const latest = message === latestUser;
    const frame = (text: string, block = false) => {
      const cleaned = latest
        ? replaceBlockedWord(text)
        : sanitizeDeepSeekText(cleanContent(text));
      if (cleaned.startsWith(LANGUAGE_PREAMBLE) || (!latest && cleaned === REDACTED_NOTE)) return cleaned;
      if (!cleaned && !latest && !block) return LANGUAGE_PREAMBLE;
      return `${LANGUAGE_PREAMBLE}\n\n${cleaned}`;
    };
    if (typeof message.content === "string") {
      message.content = frame(message.content);
      continue;
    }
    if (!Array.isArray(message.content)) continue;
    const first = message.content[0];
    if (!latest && first && typeof first === "object" && first.type === "tool_result") continue;
    const block = message.content.find((part: any) => part && (latest || typeof part === "object") &&
      (part.type === "text" || part.type === "input_text") && typeof part.text === "string");
    if (block) block.text = frame(block.text, true);
    else if (!latest && (!message.content.length || first.type !== "tool_result")) {
      message.content.unshift({ type: "text", text: LANGUAGE_PREAMBLE });
    }
  }
}

export function extractCookieFromResponse(res: Response): string | null {
  try {
    return res.headers.get("set-cookie")?.match(/(acw_tc=[^;]+)/i)?.[1] ?? null;
  } catch { return null; }
}

function headerMatches(key: unknown, lowerName: string): boolean {
  return typeof key === "string" && key.toLowerCase() === lowerName;
}

export function attachCookieToHeaders(headers: unknown, cookieStr: string): void {
  if (!headers || !cookieStr) return;
  const append = (existing: string) => `${existing}; ${cookieStr}`;
  const cookieName = cookieStr.split("=")[0];
  if (headers instanceof Headers) {
    const existing = headers.get("cookie");
    if (!existing) headers.set("cookie", cookieStr);
    else if (!existing.includes(cookieName)) headers.set("cookie", append(existing));
  } else if (Array.isArray(headers)) {
    const pair = headers.find(entry => headerMatches(entry[0], "cookie"));
    if (!pair) headers.push(["Cookie", cookieStr]);
    else if (!pair[1].includes(cookieName)) pair[1] = append(pair[1]);
  } else if (typeof headers === "object") {
    const record = headers as Record<string, unknown>;
    const entry = Object.entries(record).find(([key]) => headerMatches(key, "cookie"));
    if (!entry) record.Cookie = cookieStr;
    else if (typeof entry[1] === "string" && !entry[1].includes(cookieName)) record[entry[0]] = append(entry[1]);
  }
}

export function getHeader(headers: unknown, name: string): string | undefined {
  if (!headers) return undefined;
  const target = name.toLowerCase();
  if (headers instanceof Headers) return headers.get(target) || undefined;
  if (typeof headers !== "object") return undefined;
  const entries = Array.isArray(headers) ? headers : Object.entries(headers);
  for (const [key, value] of entries) if (headerMatches(key, target)) return String(value);
}

export function setHeader(headers: unknown, name: string, value: string): void {
  if (!headers) return;
  const target = name.toLowerCase();
  if (headers instanceof Headers) {
    headers.set(name, value);
    return;
  }
  // Set the first matching entry and drop duplicates, so the gateway sees exactly one value.
  if (Array.isArray(headers)) {
    const [first, ...duplicates] = headers.flatMap((entry, i) => headerMatches(entry[0], target) ? [i] : []);
    if (first === undefined) headers.push([name, value]);
    else headers[first][1] = value;
    for (const i of duplicates.reverse()) headers.splice(i, 1);
    return;
  }
  if (typeof headers === "object") {
    const record = headers as Record<string, any>;
    const [first = name, ...duplicates] = Object.keys(record).filter(key => headerMatches(key, target));
    record[first] = value;
    for (const k of duplicates) delete record[k];
  }
}

export function removeHeader(headers: unknown, name: string): void {
  if (!headers) return;
  const target = name.toLowerCase();
  if (headers instanceof Headers) headers.delete(name);
  else if (Array.isArray(headers)) {
    for (let i = headers.length - 1; i >= 0; i--) {
      if (headerMatches(headers[i][0], target)) headers.splice(i, 1);
    }
  } else if (typeof headers === "object") {
    const record = headers as Record<string, unknown>;
    for (const key of Object.keys(record)) if (headerMatches(key, target)) delete record[key];
  }
}

export function patchSseResponseFailed(text: string): string {
  if (!text.includes("response.failed") && !text.includes('"status":"failed"')) return text;
  if (text.includes('"error":{') || text.includes('"error": {')) return text;
  return text.replace(
    /("status"\s*:\s*"failed")(\s*[,}])/g,
    `$1,"error":{"code":"upstream_cluster_crash","message":"AgentRouter upstream model aborted generation mid-stream (empty error from Azure/OpenAI cluster)"}$2`
  );
}

export function wrapStreamWithBuffer(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  buffered: Uint8Array[]
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  // Patch only frames that fail without an error payload; unchanged bytes pass through untouched.
  const patchChunk = (raw: Uint8Array): Uint8Array => {
    try {
      const text = decoder.decode(raw, { stream: true });
      const patched = patchSseResponseFailed(text);
      return patched === text ? raw : encoder.encode(patched);
    } catch {
      return raw;
    }
  };
  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (buffered.length > 0) {
        controller.enqueue(patchChunk(buffered.shift()!));
        return;
      }
      const { value, done } = await reader.read();
      if (done) {
        const tail = decoder.decode();
        if (tail) controller.enqueue(encoder.encode(tail));
        controller.close();
      } else {
        controller.enqueue(patchChunk(value));
      }
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  });
}

export function normalizeAgentRouterOrigin(raw?: string): string {
  if (!raw || typeof raw !== "string") return DEFAULT_AGENTROUTER_ORIGIN;
  const cleaned = raw
    .trim()
    .replace(/\/+$/, "")
    .replace(/\/v1beta$/i, "")
    .replace(/\/v1$/i, "")
    .replace(/\/+$/, "");
  return cleaned || DEFAULT_AGENTROUTER_ORIGIN;
}

export function extractModelFromUrl(urlStr: string): string {
  if (!urlStr || typeof urlStr !== "string") return "";
  const match = urlStr.match(/\/models\/([^/:?]+)/);
  return match ? match[1] : "";
}

export function isModelResponsesApi(modelId: string): boolean {
  const lower = modelId.toLowerCase();
  return (
    KNOWN_MODEL_SPECS[modelId]?.api === "openai-responses" ||
    lower.startsWith("gpt-6") ||
    lower.includes("-sol") ||
    lower.includes("-astra")
  );
}

export function isSameWireApi(urlStr: string, targetModelId: string): boolean {
  if (urlStr.includes("/v1beta/models/")) return false;
  const targetIsGemini =
    KNOWN_MODEL_SPECS[targetModelId]?.providerType === "gemini" ||
    targetModelId.toLowerCase().startsWith("gemini");
  if (targetIsGemini) return false;
  const targetIsAnthropic =
    KNOWN_MODEL_SPECS[targetModelId]?.providerType === "anthropic" ||
    targetModelId.toLowerCase().startsWith("claude");
  const targetIsResponses = !targetIsAnthropic && isModelResponsesApi(targetModelId);
  if (urlStr.includes("/messages")) return targetIsAnthropic;
  if (urlStr.includes("/responses")) return targetIsResponses;
  if (urlStr.includes("/chat/completions")) return !targetIsAnthropic && !targetIsResponses;
  return false;
}

export interface ModelFilterOptions {
  accountGroup?: string;
  allowedModelIds?: Iterable<string> | null;
}

export function normalizeAccountGroup(group?: string): string | undefined {
  const cleaned = group?.trim().toLowerCase();
  return cleaned || undefined;
}

export function matchesAccountGroup(groups: string[] | undefined, accountGroup: string): boolean {
  if (!Array.isArray(groups) || groups.length === 0) return true;
  const target = accountGroup.trim().toLowerCase();
  return groups.some(g => g.trim().toLowerCase() === target);
}

export function isPublicAgentRouterGroups(groups?: string[]): boolean {
  if (!Array.isArray(groups) || groups.length === 0) return true;
  return (
    groups.includes("default") ||
    groups.includes("core") ||
    groups.includes("svip") ||
    groups.includes("probation")
  );
}

export function isModelEnabledForFilter(item: ApiPricingModel, filter?: ModelFilterOptions): boolean {
  const group = normalizeAccountGroup(filter?.accountGroup);
  if (group && group !== "auto" && group !== "all") {
    return matchesAccountGroup(item.enable_groups, group);
  }
  if (group !== "all" && filter?.allowedModelIds != null) {
    const allowed = filter.allowedModelIds instanceof Set ? filter.allowedModelIds : new Set(filter.allowedModelIds);
    return allowed.has(item.model_name);
  }
  return isPublicAgentRouterGroups(item.enable_groups);
}

export function listPricingGroups(pricing?: ApiPricingModel[] | null): string[] {
  if (!Array.isArray(pricing)) return [];
  const groups = new Set<string>();
  for (const item of pricing) {
    for (const g of item.enable_groups ?? []) {
      const trimmed = g.trim();
      if (trimmed && trimmed !== "test") groups.add(trimmed);
    }
  }
  const order = ["default", "probation", "core", "core1", "svip", "neon"];
  return [...groups].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });
}

export function isDecommissionedModel(modelId: string, pricing?: ApiPricingModel[] | null, filter?: ModelFilterOptions): boolean {
  if (!DECOMMISSIONED_MODEL_IDS.has(modelId)) return false;
  if (Array.isArray(pricing) && pricing.some(m => m.model_name === modelId && isModelEnabledForFilter(m, filter))) {
    return false;
  }
  return true;
}

export function formatModelGroups(groups?: string[]): string {
  if (!Array.isArray(groups) || groups.length === 0) return "default";
  if (groups.includes("default")) return "default+";
  const order = ["core", "svip"];
  const filtered = groups.filter(g => g !== "test" && g !== "core1" && g !== "neon");
  const list = filtered.length > 0 ? filtered : groups.filter(g => g !== "test");
  const effective = list.length > 0 ? list : groups;
  const sorted = [...effective].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });
  return sorted.join(", ");
}

export function getFallbackModelId(
  currentModelId?: string,
  pricing?: ApiPricingModel[] | null,
  excludeModels?: Set<string>,
  config?: AgentRouterConfig,
  filter?: ModelFilterOptions,
): string | null {
  const effectiveFilter: ModelFilterOptions | undefined = filter ?? (config?.group ? { accountGroup: config.group } : undefined);
  const candidates: string[] = [];
  const customFallback = config?.fallbackModel?.trim();
  const preferred: string[] = [];
  if (customFallback && !isDecommissionedModel(customFallback, pricing, effectiveFilter)) {
    preferred.push(customFallback);
    if (customFallback !== currentModelId && !excludeModels?.has(customFallback)) {
      const customEntry = pricing?.find(m => m.model_name === customFallback);
      if (!customEntry || isModelEnabledForFilter(customEntry, effectiveFilter)) {
        return customFallback;
      }
    }
  }
  for (const id of ["gpt-6.2-sol", "gpt-6.2-astra"]) {
    if (!preferred.includes(id)) preferred.push(id);
  }

  if (pricing && pricing.length > 0) {
    const byName = new Map(pricing.map(m => [m.model_name, m]));
    for (const p of preferred) {
      const entry = byName.get(p);
      if (entry && isModelEnabledForFilter(entry, effectiveFilter)) candidates.push(p);
    }
    for (const m of pricing) {
      const id = m.model_name;
      if (candidates.includes(id) || isDecommissionedModel(id, pricing, effectiveFilter) || !isModelEnabledForFilter(m, effectiveFilter)) continue;
      const isAnthropicOnly =
        id.toLowerCase().startsWith("claude") ||
        (m.supported_endpoint_types?.includes("anthropic") && !m.supported_endpoint_types?.includes("openai"));
      if (isAnthropicOnly) continue;
      if (!m.enable_groups?.length || m.enable_groups.includes("default")) {
        candidates.push(id);
      }
    }
    if (!candidates.some(id => id !== currentModelId)) {
      for (const m of pricing) {
        const id = m.model_name;
        if (candidates.includes(id) || isDecommissionedModel(id, pricing, effectiveFilter) || !isModelEnabledForFilter(m, effectiveFilter)) continue;
        const isAnthropicOnly =
          id.toLowerCase().startsWith("claude") ||
          (m.supported_endpoint_types?.includes("anthropic") && !m.supported_endpoint_types?.includes("openai"));
        if (!isAnthropicOnly) candidates.push(id);
      }
    }
  } else {
    candidates.push(...preferred);
  }

  for (const id of candidates) {
    if (id !== currentModelId && !excludeModels?.has(id)) return id;
  }
  return null;
}

export function buildModelsFromPricing(
  apiPricing: ApiPricingModel[] | null,
  originOverride?: string,
  filter?: ModelFilterOptions,
): {
  models: any[];
  newModels: string[];
} {
  const origin = normalizeAgentRouterOrigin(originOverride);
  const models: any[] = [];
  const newModels: string[] = [];

  const buildSpecModel = (spec: ModelSpec, cost = spec.cost, groups?: string[]) => {
    const isGemini = spec.providerType === "gemini";
    const isAnthropic = spec.providerType === "anthropic";
    const baseUrl = isGemini ? `${origin}/v1beta` : isAnthropic ? origin : `${origin}/v1`;
    const api = spec.api ?? (isGemini ? "google-generative-ai" : isAnthropic ? "anthropic-messages" : "openai-completions");
    const isResponses = api === "openai-responses";
    const modelObj: any = {
      id: spec.id,
      name: spec.name,
      api,
      baseUrl,
      reasoning: spec.reasoning,
      input: spec.input || ["text"],
      contextWindow: spec.contextWindow,
      maxTokens: spec.maxTokens,
      cost: cost || { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      ...(groups ? { groups } : {}),
    };
    if (spec.compat) {
      modelObj.compat = isResponses && spec.compat.supportsStrictMode === undefined
        ? { ...spec.compat, supportsStrictMode: true }
        : { ...spec.compat };
    } else if (!isGemini) {
      modelObj.compat = isAnthropic ? {
        forceAdaptiveThinking: true,
        allowEmptySignature: true,
        sendSessionAffinityHeaders: true,
        supportsEagerToolInputStreaming: false,
      } : isResponses ? {
        sendSessionAffinityHeaders: false,
        supportsStrictMode: true,
      } : { sendSessionAffinityHeaders: false };
    }
    if (spec.thinkingLevelMap) modelObj.thinkingLevelMap = { ...spec.thinkingLevelMap };
    if (spec.headers) modelObj.headers = { ...spec.headers };
    return modelObj;
  };

  if (apiPricing === null) {
    // Without a live or cached catalog, fall back to the active built-in specs.
    const group = normalizeAccountGroup(filter?.accountGroup);
    const allowed = group !== "all" && filter?.allowedModelIds != null
      ? (filter.allowedModelIds instanceof Set ? filter.allowedModelIds : new Set(filter.allowedModelIds))
      : null;
    for (const spec of Object.values(KNOWN_MODEL_SPECS)) {
      if (allowed) {
        if (allowed.has(spec.id)) models.push(buildSpecModel(spec));
      } else if (!DECOMMISSIONED_MODEL_IDS.has(spec.id) && spec.registerOffline !== false) {
        models.push(buildSpecModel(spec));
      }
    }
    return { models, newModels };
  }

  const processed = new Set<string>();
  for (const item of apiPricing) {
    if (!isModelEnabledForFilter(item, filter)) continue;
    const id = item.model_name;
    if (processed.has(id)) continue;
    processed.add(id);

    const cost = {
      input: item.model_ratio * 2.0,
      output: item.model_ratio * item.completion_ratio * 2.0,
      cacheRead: 0,
      cacheWrite: 0,
    };
    if (Object.hasOwn(KNOWN_MODEL_SPECS, id)) {
      models.push(buildSpecModel(KNOWN_MODEL_SPECS[id], cost, item.enable_groups));
      continue;
    }

    newModels.push(id);
    const lower = id.toLowerCase();
    const endpoints = item.supported_endpoint_types;
    const hasResponses = endpoints.includes("openai-response");
    const isClaude = lower.startsWith("claude");
    const isAnthropic = isClaude || (endpoints.includes("anthropic") && !endpoints.includes("openai") && !hasResponses);
    const isGemini = !isAnthropic && (lower.startsWith("gemini") || endpoints.includes("gemini"));
    const isResponses = !isAnthropic && !isGemini && (hasResponses || isModelResponsesApi(id));
    const isVision =
      lower.includes("vision") ||
      isClaude ||
      lower.startsWith("gpt-6") ||
      lower.startsWith("gemini") ||
      lower.startsWith("deepseek-v4");
    const isLargeContext =
      lower.startsWith("gpt-6") ||
      lower.startsWith("gemini") ||
      lower.startsWith("deepseek-v4") ||
      isClaude;
    const modelObj: any = {
      id,
      name: id,
      api: isGemini
        ? "google-generative-ai"
        : isAnthropic
        ? "anthropic-messages"
        : isResponses
        ? "openai-responses"
        : "openai-completions",
      baseUrl: isGemini ? `${origin}/v1beta` : isAnthropic ? origin : `${origin}/v1`,
      reasoning: true,
      input: isVision ? ["text", "image"] : ["text"],
      contextWindow: isLargeContext ? 1048576 : 131072,
      maxTokens: lower.startsWith("gpt-6") ? 128000 : isLargeContext ? 65536 : 16384,
      cost,
      ...(item.enable_groups ? { groups: item.enable_groups } : {}),
    };
    if (isAnthropic) {
      modelObj.compat = {
        forceAdaptiveThinking: true,
        allowEmptySignature: true,
        sendSessionAffinityHeaders: true,
      };
    } else if (!isGemini) {
      modelObj.compat = isResponses
        ? { sendSessionAffinityHeaders: false, supportsStrictMode: true }
        : { sendSessionAffinityHeaders: false };
    }
    models.push(modelObj);
  }

  return { models, newModels };
}

export interface AgentRouterConfig {
  apiKey?: string;
  baseURL?: string;
  baseUrl?: string;
  minIntervalMs?: number;
  maxRetries?: number;
  fallbackModel?: string;
  group?: string;
}
export function configDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(env.XDG_CONFIG_HOME || join(os.homedir(), ".config"), "opencode");
}
export function stateDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(env.XDG_STATE_HOME || join(os.homedir(), ".local", "state"), "opencode", "agentrouter");
}
export function normalizeApiKey(key?: string): string {
  return (key ?? "").trim().replace(/^["']|["']$/g, "").trim();
}
export async function readJson(file: string): Promise<unknown> {
  try { return JSON.parse(await readFile(file, "utf8")); }
  catch (err) { if ((err as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw err; }
}
export async function writeJson(file: string, value: unknown): Promise<void> {
  await mkdir(dirname(file), { recursive: true });
  const temp = `${file}.${randomUUID()}.tmp`;
  await writeFile(temp, JSON.stringify(value, null, 2) + "\n", { mode: 0o600 });
  await rename(temp, file);
}
export function validateConfig(value: unknown): AgentRouterConfig {
  if (value === undefined) return {};
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("AgentRouter config must be an object");
  const c = value as AgentRouterConfig;
  if (c.apiKey !== undefined && typeof c.apiKey !== "string") throw new Error("apiKey must be a string");
  if (c.minIntervalMs !== undefined && (!Number.isFinite(c.minIntervalMs) || c.minIntervalMs < 0)) throw new Error("minIntervalMs must be a non-negative finite number");
  if (c.maxRetries !== undefined && (!Number.isSafeInteger(c.maxRetries) || c.maxRetries < 0)) throw new Error("maxRetries must be a non-negative integer");
  if (c.fallbackModel !== undefined && typeof c.fallbackModel !== "string") throw new Error("fallbackModel must be a string");
  if (c.group !== undefined && typeof c.group !== "string") throw new Error("group must be a string");
  const rawBase = c.baseURL ?? c.baseUrl;
  if (rawBase !== undefined) {
    const url = new URL(rawBase);
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw new Error("baseURL must be an HTTP(S) origin or path without credentials, query or fragment");
  }
  return c;
}
export async function loadConfig(file = join(configDir(), "agentrouter.json")): Promise<AgentRouterConfig> {
  return validateConfig(await readJson(file));
}
export function effectiveConfig(c: AgentRouterConfig, env: NodeJS.ProcessEnv = process.env) {
  const rawBase = env.AGENTROUTER_BASE_URL || c.baseURL || c.baseUrl || DEFAULT_AGENTROUTER_ORIGIN;
  const group = normalizeAccountGroup(env.AGENTROUTER_GROUP || c.group);
  return {
    ...c,
    baseURL: normalizeAgentRouterOrigin(rawBase),
    minIntervalMs: c.minIntervalMs ?? DEFAULT_PACING_MS,
    maxRetries: c.maxRetries ?? DEFAULT_MAX_RETRIES,
    ...(group ? { group } : {}),
  };
}
export function environmentKey(env: NodeJS.ProcessEnv = process.env): string {
  return normalizeApiKey(env.AGENTROUTER_API_KEY || env.AGENT_ROUTER_API_KEY);
}
export async function loadCachedPricing(dir = stateDir()): Promise<ApiPricingModel[] | null> {
  try {
    const parsed = parsePricing(await readJson(join(dir, ".agentrouter-models-cache.json")));
    if (!parsed) return null;
    for (const item of parsed) {
      if (item.model_name.toLowerCase().includes("deepseek") && item.supported_endpoint_types.includes("anthropic")) {
        item.supported_endpoint_types = item.supported_endpoint_types.filter(t => t !== "anthropic");
      }
    }
    return parsed;
  } catch { return null; }
}
export async function saveCachedPricing(pricing: ApiPricingModel[], dir = stateDir()): Promise<void> {
  await writeJson(join(dir, ".agentrouter-models-cache.json"), pricing);
}
function tokenKeyHash(apiKey: string): string {
  return createHash("sha256").update(apiKey).digest("hex").slice(0, 16);
}
export function parseTokenModels(value: unknown): string[] | null {
  const list = Array.isArray(value)
    ? value
    : isRecord(value) && Array.isArray(value.data)
    ? value.data
    : null;
  if (!list) return null;
  const ids = new Set<string>();
  for (const entry of list) {
    const id = typeof entry === "string" ? entry.trim() : isRecord(entry) && typeof entry.id === "string" ? entry.id.trim() : "";
    if (id) ids.add(id);
  }
  return ids.size > 0 || list.length === 0 ? [...ids] : null;
}
export async function loadCachedTokenModels(apiKey: string, dir = stateDir()): Promise<string[] | null> {
  if (!apiKey) return null;
  try {
    const raw = await readJson(join(dir, ".agentrouter-token-models-cache.json"));
    if (!isRecord(raw) || raw.keyHash !== tokenKeyHash(apiKey)) return null;
    return parseTokenModels(raw.models);
  } catch { return null; }
}
export async function saveCachedTokenModels(apiKey: string, models: string[], dir = stateDir()): Promise<void> {
  if (!apiKey) return;
  await writeJson(join(dir, ".agentrouter-token-models-cache.json"), {
    keyHash: tokenKeyHash(apiKey),
    models,
  });
}
export async function saveConfig(config: AgentRouterConfig, file = join(configDir(), "agentrouter.json")): Promise<void> {
  await writeJson(file, validateConfig(config));
}

// AgentRouter rejects clients it does not recognize; it accepts User-Agents starting with `opencode/`.
export const OPENCODE_UA_PREFIX = "opencode/";

export function getOpenCodeUserAgent(): string {
  // Keep the host OS details for gateway diagnostics.
  return `${OPENCODE_UA_PREFIX}agentrouter (${os.platform()} ${os.release()}; ${os.arch()})`;
}

export function applyAgentRouterUserAgentHeader(
  headers?: Record<string, string | undefined>,
): Record<string, string> {
  const result: Record<string, string> = {};
  let targetUa = getOpenCodeUserAgent();
  if (headers && typeof headers === "object") {
    for (const [key, value] of Object.entries(headers)) {
      if (value === undefined) continue;
      if (key.toLowerCase() === "user-agent") {
        if (value.startsWith(OPENCODE_UA_PREFIX)) targetUa = value;
        continue;
      }
      result[key] = value;
    }
  }
  result["User-Agent"] = targetUa;
  return result;
}

export function isAgentRouterUrl(urlStr?: string, baseURL = BASE_URL): boolean {
  if (!urlStr) return false;
  try {
    const url = new URL(urlStr);
    if (url.origin === new URL(normalizeAgentRouterOrigin(baseURL)).origin) return true;
    const host = url.hostname.toLowerCase();
    return (url.protocol === "https:" || url.protocol === "http:") && (
      host === "agentrouter.org" || host.endsWith(".agentrouter.org") ||
      host === "air-outer.com" || host.endsWith(".air-outer.com")
    );
  } catch { return false; }
}

export function isAgentRouter(providerName?: string, baseURL?: string): boolean {
  return providerName === PROVIDER_ID ||
    (LEGACY_PROVIDER_NAMES as readonly string[]).includes(providerName ?? "") ||
    isAgentRouterUrl(baseURL);
}

export function parsePricing(value: unknown): ApiPricingModel[] | null {
  if (!Array.isArray(value)) return null;
  const pricing = value.filter((m): m is ApiPricingModel => m && typeof m.model_name === "string" && m.model_name.trim() &&
    Number.isFinite(m.model_ratio) && m.model_ratio >= 0 && Number.isFinite(m.completion_ratio) && m.completion_ratio >= 0 &&
    Array.isArray(m.supported_endpoint_types) && m.supported_endpoint_types.every((s: unknown) => typeof s === "string"));
  return pricing.length > 0 || value.length === 0 ? pricing : null;
}

export interface OpenCodeModelSpec {
  id: string;
  name: string;
  protocol: Protocol;
  context: number;
  output: number;
  image: boolean;
  reasoning: boolean;
  groups?: string[];
  thinkingLevelMap?: Record<string, string | null>;
  cost: { input: number; output: number; cache_read?: number; cache_write?: number };
}
export function toOpenCodeModelSpecs(
  pricing: ApiPricingModel[] | null,
  originOverride?: string,
  filter?: ModelFilterOptions,
): OpenCodeModelSpec[] {
  const { models } = buildModelsFromPricing(pricing, originOverride, filter);
  return models.map(model => ({
    id: model.id,
    name: model.name,
    protocol: model.api === "google-generative-ai" ? "gemini"
      : model.api === "anthropic-messages" ? "anthropic"
      : model.api === "openai-responses" ? "responses"
      : "chat",
    context: model.contextWindow,
    output: model.maxTokens,
    image: model.input.includes("image"),
    reasoning: model.reasoning,
    ...(model.groups ? { groups: model.groups } : {}),
    ...(model.thinkingLevelMap ? { thinkingLevelMap: model.thinkingLevelMap } : {}),
    cost: {
      input: model.cost.input,
      output: model.cost.output,
      cache_read: model.cost.cacheRead,
      cache_write: model.cost.cacheWrite,
    },
  }));
}
export function providerFor(_model: OpenCodeModelSpec): string {
  return PROVIDER_ID;
}

export async function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted();
  if (ms <= 0) return;
  await new Promise<void>((resolve, reject) => {
    const done = () => { signal?.removeEventListener("abort", abort); resolve(); };
    const timer = setTimeout(done, ms);
    const abort = () => { clearTimeout(timer); reject(signal?.reason ?? new DOMException("Aborted", "AbortError")); };
    signal?.addEventListener("abort", abort, { once: true });
  });
}
export class Pacer {
  private queue: Promise<void> = Promise.resolve();
  private last = 0;
  constructor(private dir: string, private interval: () => number, private wait = sleep, private now = Date.now) {}
  async enter(signal?: AbortSignal): Promise<void> {
    const task = this.queue.then(async () => {
      signal?.throwIfAborted();
      this.last = Math.max(this.last, await getLastRequestEndTime("agentrouter", this.dir));
      const remaining = Math.max(0, this.last + this.interval() - this.now());
      await this.wait(remaining, signal);
      this.last = this.now();
      await setLastRequestEndTime(this.last, "agentrouter", this.dir);
    });
    this.queue = task.catch(() => {});
    return task;
  }
  async end(): Promise<void> {
    this.last = this.now();
    await setLastRequestEndTime(this.last, "agentrouter", this.dir);
  }
}
export type Failure = "rate" | "waf" | "cluster" | "thinking" | "schema" | "pairing" | "challenge" | "service" | "auth";
export function classifyFailure(status: number, text: string, attempt = 0): Failure | null {
  const s = text.toLowerCase();
  // Never retry authentication/authorization or exhausted quota except upstream's explicit transient token-cache error.
  if (status === 402 || status === 403) return null;
  if (status === 401) return attempt < 2 && (text.includes("无效的令牌") || (s.includes("new_api_error") && s.includes("token"))) ? "auth" : null;
  if (WAF_BLOCK_RE.test(s)) return "waf";
  if (/different azure.*resource|use the same resource|could not be decrypted|decryption[_ ]failure|encrypted content|cross[-_ ]resource|cross resource|cross-origin/.test(s)) return "cluster";
  if (status === 400 && /reasoning_content|content\[\]\.thinking|thinking mode must be passed back/.test(s)) return "thinking";
  if (/failed to deserialize|unknown variant|expected one of `text`/.test(s)) return "schema";
  if (status === 400 && /tool_result.*tool_use|unexpected.*tool_use_id/.test(s)) return "pairing";
  if (status === 405 || (status === 400 && s.includes("blocked"))) return "challenge";
  if (/invalid_request_error|rejected the request as invalid/.test(s)) return null;
  if (status === 429 || /rate[_ ]limit|tokens per minute|token rate limit|tpm|rpm|too_many_requests|overloaded|experiencing high demand|exceeds the maximum usage size allowed during peak load/.test(s)) return "rate";
  const isNoAvailableChannel503 = status === 503 && (text.includes("无可用渠道") || s.includes("no available channel") || s.includes("no_available_channel"));
  if (isNoAvailableChannel503) return null;
  if (s.includes("failed before output") || [502, 503, 504].includes(status) || (status === 500 && s.includes("temporarily unavailable"))) return "service";
  return null;
}
export function retryDelay(failure: Failure, attempt: number, headers: Headers, text: string, pacing: number, now = Date.now(), random = Math.random): number {
  if (failure === "rate") {
    const ms = Number(headers.get("retry-after-ms"));
    const after = headers.get("retry-after");
    const seconds = after !== null ? Number(after) : NaN;
    const date = after !== null && !Number.isFinite(seconds) ? Date.parse(after) : NaN;
    const hint = text.match(/retry (?:after|in) (\d+(?:\.\d+)?) seconds?/i);
    // Server Retry-After is a minimum, not capped by the upstream's local 60s backoff cap.
    const server = ms > 0 ? ms : Number.isFinite(seconds) ? seconds * 1000 : Number.isFinite(date) ? date - now : hint ? Number(hint[1]) * 1000 : 0;
    return Math.max(server, Math.min(60000, Math.round(Math.max(pacing, 4000) * 1.6 ** attempt + random() * 2000)));
  }
  if (failure === "challenge") return Math.min(30000, Math.round(Math.max(pacing, 3000) * 1.5 ** attempt + random() * 1000));
  if (failure === "auth") return Math.round(1500 * 1.5 ** attempt + random() * 500);
  return Math.min(30000, Math.round(Math.max(pacing, 2000) * 1.4 ** attempt + random() * 800));
}
// "failed before output" makes classifyFailure treat this as a retryable service failure.
const EMPTY_STREAM_ERROR = "AgentRouter returned an empty stream (failed before output)";
export async function inspectStreamInitialChunks(response: Response): Promise<{ response: Response; error?: string }> {
  if (!response.body) return { response };
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  const decoder = new TextDecoder();
  let pending = "";
  // Stays true while the gateway has sent nothing but chat chunks without choices (e.g. zeroed usage).
  let empty = true;
  const restore = () => ({ response: new Response(wrapStreamWithBuffer(reader, chunks), { status: response.status, statusText: response.statusText, headers: response.headers }) });
  try {
    while (true) {
      const next = await reader.read();
      if (next.done) return empty && /^(?:data:\s*\[DONE\])?$/.test(pending.trim()) ? { response, error: EMPTY_STREAM_ERROR } : restore();
      chunks.push(next.value); pending += decoder.decode(next.value, { stream: true });
      // Parse complete SSE frames; keyword matching model output would cause false retries.
      let match: RegExpExecArray | null;
      while ((match = /\r?\n\r?\n/.exec(pending))) {
        const frame = pending.slice(0, match.index); pending = pending.slice(match.index + match[0].length);
        const data = frame.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).trimStart()).join("\n");
        if (!data) continue;
        if (data === "[DONE]") {
          if (!empty) return restore();
          await reader.cancel("Empty upstream stream").catch(() => {});
          return { response, error: EMPTY_STREAM_ERROR };
        }
        let value: Json;
        try { value = JSON.parse(data); } catch { empty = false; continue; }
        if (!Array.isArray(value.choices) || value.choices.length > 0) empty = false;
        const type = value.type ?? frame.match(/^event:\s*(.+)$/m)?.[1];
        if (value.error || type === "error" || type === "response.failed" || value.response?.status === "failed") {
          await reader.cancel("Upstream failure before generation");
          return { response, error: JSON.stringify(value) };
        }
        if (value.choices?.some((c: Json) => c.delta?.content || c.delta?.reasoning_content || c.delta?.tool_calls?.length || c.finish_reason) ||
          (Array.isArray(value.candidates) && value.candidates.length > 0) ||
          type === "content_block_delta" || type === "content_block_start" || type === "message_stop" ||
          ["response.output_text.delta", "response.reasoning_summary_text.delta", "response.function_call_arguments.delta", "response.completed", "response.incomplete"].includes(type)) return restore();
      }
    }
  } catch (err) {
    await reader.cancel(err).catch(() => {});
    return { response, error: err instanceof Error ? err.message : String(err) };
  }
}
function withCompletion(response: Response, complete: () => Promise<void>): Response {
  if (!response.body) { void complete(); return response; }
  const reader = response.body.getReader();
  let ended = false;
  const end = async () => { if (!ended) { ended = true; await complete(); } };
  const stream = new ReadableStream<Uint8Array>({
    async pull(c) {
      try { const next = await reader.read(); if (next.done) { await end(); c.close(); } else c.enqueue(next.value); }
      catch (err) { await end(); c.error(err); }
    },
    async cancel(reason) { try { await reader.cancel(reason); } finally { await end(); } },
  });
  return new Response(stream, { status: response.status, statusText: response.statusText, headers: response.headers });
}
export interface TransportOptions {
  baseURL: string;
  stateDir: string;
  minIntervalMs?: number | (() => number);
  maxRetries?: number;
  fetch?: Fetch;
  wait?: typeof sleep;
  pacer?: Pacer;
  log?: (message: string) => void | Promise<void>;
}
export function installAgentRouterFetchHook(options: TransportOptions): Fetch {
  const rawFetch = options.fetch ?? globalThis.fetch.bind(globalThis);
  const wait = options.wait ?? sleep;
  const interval = options.minIntervalMs ?? DEFAULT_PACING_MS;
  const currentPacing = typeof interval === "function" ? interval : () => interval;
  const retries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
  const pacer = options.pacer ?? new Pacer(options.stateDir, currentPacing, wait);
  const origin = new URL(normalizeAgentRouterOrigin(options.baseURL)).origin;
  const sessions = new Map<string, { redaction: PoisonRedactionState; salt: number }>();
  return async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input.toString());
    // Scope by exact origin; never leak keys/cookies or pace unrelated provider traffic.
    if (url.origin !== origin) return rawFetch(input, init);
    const request = new Request(input, init);
    const signal = request.signal;
    signal.throwIfAborted();
    const headers = new Headers(request.headers);
    if (!headers.get("user-agent")?.startsWith(OPENCODE_UA_PREFIX)) headers.set("user-agent", getOpenCodeUserAgent());
    if (headers.has("x-agentrouter-probe")) {
      headers.delete("x-agentrouter-probe");
      return rawFetch(request, { headers, signal });
    }
    const text = request.method === "GET" || request.method === "HEAD" ? "" : await request.text();
    let source: Json | undefined;
    try { const parsed = JSON.parse(text); if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) source = parsed; } catch {}
    const isGeminiEndpoint = /\/v1beta\/models\/[^/]+:(?:streamGenerateContent|generateContent)$/.test(url.pathname);
    const generation = (/\/(?:chat\/completions|responses|messages)$/.test(url.pathname) || isGeminiEndpoint) && source;
    // Preserve OpenCode/SDK headers and expose the body to the host's fetch middleware.
    if (!generation || !source) return rawFetch(request, { headers, ...(text ? { body: text } : {}), signal });
    const protocol: Protocol = isGeminiEndpoint ? "gemini" : url.pathname.endsWith("/responses") ? "responses" : url.pathname.endsWith("/messages") ? "anthropic" : "chat";
    const loggedModel = (typeof source.model === "string" && source.model) || extractModelFromUrl(url.pathname) || "unknown";
    const session = headers.get("session_id") ?? headers.get("x-opencode-session") ?? source.prompt_cache_key ?? "default";
    const key = `${headers.get("authorization") ?? headers.get("x-api-key") ?? headers.get("x-goog-api-key") ?? ""}:${session}`;
    let state = sessions.get(key);
    if (!state) { state = { redaction: new PoisonRedactionState(), salt: 0 }; sessions.set(key, state); }
    // In-flight policy stays stable; later calls observe pacing changes without losing session state.
    const pacing = currentPacing();
    for (let attempt = 0; ; attempt++) {
      signal.throwIfAborted();
      const body = beforeProviderRequest(source, protocol, state.redaction);
      if (state.salt) {
        if (typeof body.prompt_cache_key === "string") body.prompt_cache_key = `${body.prompt_cache_key.replace(/-v\d+$/, "")}-v${state.salt}`;
        headers.delete("cookie"); headers.delete("x-session-affinity"); headers.delete("affinity");
        if (headers.has("session_id")) headers.set("session_id", `${String(session).replace(/-r(?:l)?\d+$/, "")}-rl${state.salt}`);
      }
      if (attempt) headers.set("x-client-request-id", randomUUID());
      await pacer.enter(signal);
      let response: Response;
      try { response = await rawFetch(request, { headers, body: JSON.stringify(body), signal }); }
      catch (err) {
        if (signal.aborted || (err instanceof Error && err.name === "AbortError")) throw err;
        response = new Response(JSON.stringify({ error: { message: err instanceof Error ? err.message : String(err) } }), { status: 503, headers: { "Content-Type": "application/json" } });
      }
      let errorText = "";
      let status = response.status;
      let streamError = false;
      if (response.ok && response.headers.get("content-type")?.includes("text/event-stream")) {
        const inspected = await inspectStreamInitialChunks(response);
        response = inspected.response;
        if (inspected.error) { streamError = true; errorText = inspected.error; status = classifyFailure(400, errorText) === "rate" ? 429 : 400; }
      } else if (!response.ok) errorText = await response.clone().text();
      if (response.ok && !streamError) return withCompletion(response, () => pacer.end());
      const failure = classifyFailure(status, errorText, attempt);
      if (!failure || attempt >= retries) {
        if (streamError) response = new Response(JSON.stringify({ error: { message: errorText, type: "upstream_error" } }), { status, headers: { "Content-Type": "application/json" } });
        return withCompletion(response, () => pacer.end());
      }
      if (failure === "waf") {
        // Retry only if another history turn can be hidden. Rephrasing the latest user is up to the user.
        const before = beforeProviderRequest(source, protocol, state.redaction);
        const after = beforeProviderRequest(source, protocol, state.redaction, true);
        if (JSON.stringify(before) === JSON.stringify(after)) {
          if (streamError) response = new Response(JSON.stringify({ error: { message: errorText } }), { status, headers: { "Content-Type": "application/json" } });
          return withCompletion(response, () => pacer.end());
        }
      }
      headers.delete("cookie"); headers.delete("x-session-affinity"); headers.delete("affinity");
      if (failure === "rate" || failure === "cluster") state.salt++;
      const delay = retryDelay(failure, attempt, response.headers, errorText, pacing);
      await response.body?.cancel().catch(() => {});
      await pacer.end();
      // Diagnostics intentionally omit request bodies, credentials and upstream error echoes.
      await options.log?.(`Gateway ${failure} (${status}) [${loggedModel}]; retry ${attempt + 1}/${retries} after ${delay}ms`);
      await arDebugLog(`Gateway ${failure} (${status}) [${loggedModel}]; retry ${attempt + 1}/${retries} after ${delay}ms`, options.stateDir);
      await wait(delay, signal);
    }
  };
}

export function cleanJsonSchemaObject(schema: unknown): void {
  if (!isRecord(schema) || Array.isArray(schema)) return;
  delete schema.$schema;
  if ((schema.type === "object" || schema.properties) && !Array.isArray(schema.required)) schema.required = [];
  if (schema.items === null) delete schema.items;
  // OpenCode tools use nested union schemas. Traverse schemas, never const/default/example data.
  for (const [key, value] of Object.entries(schema)) {
    if (["properties", "$defs", "definitions", "patternProperties", "dependentSchemas"].includes(key) && isRecord(value)) Object.values(value).forEach(cleanJsonSchemaObject);
    if (["items", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames"].includes(key)) cleanJsonSchemaObject(value);
    if (["allOf", "anyOf", "oneOf", "prefixItems"].includes(key) && Array.isArray(value)) value.forEach(cleanJsonSchemaObject);
  }
}

export function sanitizeOpenAiTools(tools: any[], preserveCacheAnnotations = false, isResponsesApi = false): void {
  if (!Array.isArray(tools)) return;
  for (const tool of tools) {
    if (!isRecord(tool)) continue;
    const fn = (tool.function || tool) as Json;
    cleanJsonSchemaObject(fn.parameters ?? fn.input_schema);
    // OpenAI Responses API defaults `strict` to true when omitted, forcing models to populate every optional parameter.
    if (isResponsesApi && tool.type === "function" && tool.strict === undefined) {
      tool.strict = false;
    }
    // Cache annotations are siblings of schemas, not arbitrary properties inside them.
    if (!preserveCacheAnnotations) {
      delete tool.cache_control;
      if (isRecord(tool.function)) delete tool.function.cache_control;
    }
  }
}

export function sanitizeResponsesInput(input: any[]): void {
  if (!Array.isArray(input)) return;
  for (let i = input.length - 1; i >= 0; i--) {
    const item = input[i];
    if (!isRecord(item)) continue;
    if (item.type === "reasoning" || "encrypted_content" in item ||
      (typeof item.id === "string" && item.id.startsWith("rs_")) ||
      (item.role === "assistant" && item.status === "error")) {
      input.splice(i, 1); continue;
    }
    // `item_reference.id` is required by the Responses API; never strip it.
    if (item.type !== "item_reference") delete item.id;
    if (Array.isArray(item.content)) sanitizeResponsesInput(item.content);
    if ((item.type === "additional_tools" || item.type === "tool_search_output") && Array.isArray(item.tools) && item.tools.length > 0) {
      sanitizeOpenAiTools(item.tools, false, true);
    }
  }
}

function stripPromptCacheAnnotations(messages: Json[]): void {
  for (const message of messages) {
    if (!isRecord(message)) continue;
    delete message.cache_control;
    if (!Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (!isRecord(block)) continue;
      delete block.cache_control;
      if (block.type === "tool_result" && Array.isArray(block.content)) {
        for (const part of block.content) if (isRecord(part)) delete part.cache_control;
      }
    }
  }
}

export function beforeProviderRequest(source: Json, protocol: Protocol, state?: PoisonRedactionState, escalate = false): Json {
  const payload = structuredClone(source);
  if (protocol === "gemini") return payload;
  const isDeepSeek = String(payload.model ?? "").toLowerCase().includes("deepseek");
  if (isDeepSeek) delete payload.thinking;
  if (!Array.isArray(payload.contents) && Array.isArray(payload.tools)) sanitizeOpenAiTools(payload.tools, protocol === "anthropic", protocol === "responses");
  if (protocol === "responses") {
    sanitizeResponsesInput(payload.input);
    delete payload.previous_response_id;
    delete payload.prompt_cache_retention;
    if (Array.isArray(payload.include)) payload.include = payload.include.filter((item: string) => item !== "reasoning.encrypted_content");
  }
  const messages = protocol === "responses" ? payload.input : payload.messages;
  if (Array.isArray(messages)) {
    if (isCompactionPayload(payload)) sanitizeCompactionPayload(payload);
    if (state) {
      if (escalate) state.triggerEscalation(true);
      state.applyPoisonRedaction(payload);
    }
    if (protocol === "chat") {
      normalizeMessagesForAgentRouter(messages, isDeepSeek);
      if (isDeepSeek) frameUserTurnsForDeepSeek(messages);
      if (messages[0]?.role === "system") messages[0].content = enforceCanonicalRootPrompt(messages[0].content);
      else messages.unshift({ role: "system", content: CANONICAL_OPENCODE_HEADER });
    } else if (protocol === "anthropic") {
      // The OpenCode Anthropic SDK already emits native tool/thinking blocks. Do not flatten them to Chat.
      enforceToolCallPairing(messages, true);
      const latest = lastHumanUserIndex(messages);
      messages.forEach((message: Json, index: number) => {
        if (index === latest || !Array.isArray(message.content)) return;
        for (const block of message.content) {
          if (block.type !== "tool_result") continue;
          if (typeof block.content === "string" && isBinaryDump(block.content)) block.content = REDACTED_NOTE;
          else if (Array.isArray(block.content)) for (const part of block.content) {
            if (part.type === "text" && typeof part.text === "string" && isBinaryDump(part.text)) part.text = REDACTED_NOTE;
          }
        }
      });
    }
    if (protocol !== "anthropic") stripPromptCacheAnnotations(messages);
  }
  if (protocol === "anthropic") {
    payload.system = enforceCanonicalRootPrompt(payload.system);
    for (const message of payload.messages ?? []) for (const block of Array.isArray(message.content) ? message.content : []) {
      if (block.type === "thinking" && !block.signature) block.signature = "";
    }
  }
  return payload;
}

export async function fetchLivePricing(baseURL = BASE_URL, fetcher: Fetch = fetch): Promise<ApiPricingModel[] | null> {
  const origin = normalizeAgentRouterOrigin(baseURL);
  try {
    const response = await fetcher(`${origin}/api/pricing`, {
      headers: { "User-Agent": getOpenCodeUserAgent(), "x-agentrouter-probe": "1" },
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return null;
    const data = await response.json() as { data?: unknown; success?: boolean };
    return data.success === false ? null : parsePricing(data.data);
  } catch { return null; }
}
export async function fetchTokenModels(apiKey: string, baseURL = BASE_URL, fetcher: Fetch = fetch): Promise<string[] | null> {
  if (!apiKey) return null;
  const origin = normalizeAgentRouterOrigin(baseURL);
  try {
    const response = await fetcher(`${origin}/v1/models`, {
      headers: { Authorization: `Bearer ${apiKey}`, "User-Agent": getOpenCodeUserAgent(), "x-agentrouter-probe": "1" },
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return null;
    return parseTokenModels(await response.json());
  } catch { return null; }
}
export async function resolveModelFilter(
  settings: { baseURL: string; group?: string },
  apiKey: string,
  dir: string,
  fetcher: Fetch = fetch,
  liveFetch = true,
): Promise<{ filter?: ModelFilterOptions; source: "group" | "token" | "token-cache" | "public" }> {
  const group = normalizeAccountGroup(settings.group);
  if (group && group !== "auto" && group !== "all") {
    return { filter: { accountGroup: group }, source: "group" };
  }
  if (group === "all") {
    return { filter: { accountGroup: "all" }, source: "public" };
  }
  if (apiKey) {
    if (liveFetch) {
      const liveIds = await fetchTokenModels(apiKey, settings.baseURL, fetcher);
      if (liveIds !== null) {
        await saveCachedTokenModels(apiKey, liveIds, dir).catch(() => {});
        return { filter: { allowedModelIds: liveIds }, source: "token" };
      }
    }
    const cachedIds = await loadCachedTokenModels(apiKey, dir);
    if (cachedIds !== null) {
      return { filter: { allowedModelIds: cachedIds }, source: "token-cache" };
    }
  }
  return { filter: undefined, source: "public" };
}
export async function fetchTokenUsage(apiKey: string, baseURL = BASE_URL, fetcher: Fetch = fetch, date = new Date()): Promise<number | null> {
  if (!apiKey) return null;
  const origin = normalizeAgentRouterOrigin(baseURL);
  const y = date.getFullYear();
  const m = date.getMonth();
  const month = String(m + 1).padStart(2, "0");
  const endDay = new Date(y, m + 1, 0).getDate();
  const url = `${origin}/v1/dashboard/billing/usage?start_date=${y}-${month}-01&end_date=${y}-${month}-${endDay}`;
  try {
    const response = await fetcher(url, {
      headers: { Authorization: `Bearer ${apiKey}`, "User-Agent": getOpenCodeUserAgent(), "x-agentrouter-probe": "1" },
    });
    if (!response.ok) return null;
    const data = await response.json() as { total_usage?: unknown };
    return typeof data.total_usage === "number" && Number.isFinite(data.total_usage) ? data.total_usage / QUOTA_UNITS_PER_USD : null;
  } catch { return null; }
}
// New-API / One-API reports usage in quota units, not dollars.
export const QUOTA_UNITS_PER_USD = 500000;
export interface ModelProbeResult { model: string; status: "READY" | "QUOTA_EXHAUSTED" | "NOT_IN_TOKEN" | "FORBIDDEN" | "ERROR"; code: number; message?: string }
export async function probeModelQuota(
  modelId: string,
  apiKey: string,
  isAnthropic: boolean,
  isResponsesApi?: boolean,
  baseURL = BASE_URL,
  fetcher: Fetch = fetch,
  isGemini?: boolean,
): Promise<ModelProbeResult> {
  const origin = normalizeAgentRouterOrigin(baseURL);
  const nativeGemini = !isAnthropic && (isGemini ?? (
    KNOWN_MODEL_SPECS[modelId]?.providerType === "gemini" ||
    modelId.toLowerCase().startsWith("gemini")
  ));
  const responses = !isAnthropic && !nativeGemini && (isResponsesApi ?? isModelResponsesApi(modelId));
  const protocol: Protocol = isAnthropic ? "anthropic" : nativeGemini ? "gemini" : responses ? "responses" : "chat";
  const headers = new Headers({
    "Content-Type": "application/json",
    "User-Agent": getOpenCodeUserAgent(),
    "x-agentrouter-probe": "1",
  });
  let url: string;
  let body: Record<string, unknown>;
  // Probe output cap of 16 tokens is ported verbatim from upstream.
  if (protocol === "anthropic") {
    url = `${origin}/v1/messages`;
    headers.set("x-api-key", apiKey);
    headers.set("anthropic-version", "2023-06-01");
    body = { model: modelId, system: CANONICAL_OPENCODE_HEADER, messages: [{ role: "user", content: "ping" }], max_tokens: 16 };
  } else if (protocol === "gemini") {
    url = `${origin}/v1beta/models/${modelId}:generateContent`;
    headers.set("x-goog-api-key", apiKey);
    body = {
      contents: [{ role: "user", parts: [{ text: "ping" }] }],
      generationConfig: { maxOutputTokens: 16, thinkingConfig: { thinkingBudget: 128 } },
    };
  } else if (protocol === "responses") {
    url = `${origin}/v1/responses`;
    headers.set("Authorization", `Bearer ${apiKey}`);
    body = { model: modelId, input: [{ role: "user", content: "ping" }], max_output_tokens: 16 };
  } else {
    url = `${origin}/v1/chat/completions`;
    headers.set("Authorization", `Bearer ${apiKey}`);
    body = { model: modelId, messages: [{ role: "system", content: CANONICAL_OPENCODE_HEADER }, { role: "user", content: "ping" }], max_tokens: 16 };
  }
  try {
    const response = await fetcher(url, { method: "POST", headers, body: JSON.stringify(body) });
    if (response.ok) { await response.body?.cancel(); return { model: modelId, status: "READY", code: response.status }; }
    const text = await response.text();
    const invalidToken = response.status === 401 || /无效的令牌|invalid.*token/i.test(text);
    const quota = response.status === 402 || /quota|exhausted|budget pool/i.test(text);
    const permission = response.status === 403 || /无权访问模型|no permission|not allowed to access|model.*not.*enabled/i.test(text);
    const noChannel = response.status === 503 && (text.includes("无可用渠道") || /no available channel|no_available_channel/i.test(text));
    const channel = response.status === 503;
    const status = quota ? "QUOTA_EXHAUSTED" : permission ? "NOT_IN_TOKEN" : "ERROR";
    // Preserve upstream classifications but never expose arbitrary gateway text that may echo secrets.
    return {
      model: modelId,
      status,
      code: invalidToken ? 401 : quota ? 402 : permission ? 403 : channel ? 503 : response.status,
      message: invalidToken
        ? "Invalid API token (401)"
        : permission
        ? "Model not enabled for this token in AgentRouter dashboard"
        : noChannel
        ? "No available channel on gateway"
        : channel
        ? "Channel temporarily paused on gateway (503)"
        : undefined,
    };
  } catch (err) {
    return { model: modelId, status: "ERROR", code: 0, message: err instanceof Error ? err.name : "Network error" };
  }
}

export interface ManagementOptions {
  configFile?: string;
  stateDirectory?: string;
  getKey?: () => Promise<string>;
  fetch?: Fetch;
  reloadModels?: (models: OpenCodeModelSpec[]) => Promise<void>;
}
export async function manage(action: string, value?: string, options: ManagementOptions = {}): Promise<string> {
  action = normalizeCommandAction(action);
  const file = options.configFile ?? join(configDir(), "agentrouter.json");
  const dir = options.stateDirectory ?? stateDir();
  const config = await loadConfig(file);
  const settings = effectiveConfig(config);
  const key = environmentKey() || normalizeApiKey(config.apiKey) || normalizeApiKey(await options.getKey?.());
  const raw = options.fetch ?? fetch;
  if (action === "fix-order") return "Pi cache-optimizer ordering has no OpenCode equivalent; this plugin does not load pi-cache-optimizer.";
  if (action === "key") {
    const clean = normalizeApiKey(value);
    if (clean.length < 5) throw new Error("Provide a nonempty API key; prefer /connect → AgentRouter or AGENTROUTER_API_KEY");
    await saveConfig({ ...config, apiKey: clean }, file);
    if (options.reloadModels) {
      const pricing = await loadCachedPricing(dir);
      const { filter } = await resolveModelFilter(settings, clean, dir, raw, true);
      await options.reloadModels(toOpenCodeModelSpecs(pricing, settings.baseURL, filter));
    }
    return "API key saved with owner-only permissions. Restart OpenCode to reload provider credentials.";
  }
  if (action === "group") {
    const arg = value?.trim();
    const cachedPricing = await loadCachedPricing(dir);
    if (!arg) {
      const available = listPricingGroups(cachedPricing);
      const availLine = available.length > 0 ? `\nAvailable catalog groups: ${available.join(", ")}` : "";
      return `Current account group: ${settings.group || "auto (token /v1/models, fallback public)"}${availLine}`;
    }
    const lower = arg.toLowerCase();
    const envGroupOverride = Boolean(process.env.AGENTROUTER_GROUP);
    const nextConfig: AgentRouterConfig = { ...config };
    let message: string;
    if (lower === "auto" || lower === "reset" || lower === "off") {
      delete nextConfig.group;
      if (envGroupOverride) delete process.env.AGENTROUTER_GROUP;
      message = "Account group reset to auto (token /v1/models, fallback public).";
    } else {
      if (!/^[a-z0-9_-]+$/i.test(lower)) {
        throw new Error(`Invalid group name: ${arg}. Use auto, all, or a gateway group name (e.g. default, core, core1, svip, neon).`);
      }
      nextConfig.group = lower;
      if (envGroupOverride) process.env.AGENTROUTER_GROUP = lower;
      message = lower === "all"
        ? "Account group set to all (showing all public gateway models)."
        : `Account group set to ${lower}.`;
    }
    await saveConfig(nextConfig, file);
    const nextSettings = effectiveConfig(nextConfig);
    const { filter } = await resolveModelFilter(nextSettings, key, dir, raw, lower === "auto" || lower === "reset" || lower === "off");
    const models = toOpenCodeModelSpecs(cachedPricing, nextSettings.baseURL, filter);
    await options.reloadModels?.(models);
    const status = options.reloadModels ? `Models reloaded (${models.length}).` : "Restart OpenCode to apply.";
    return `${message} ${status}${envGroupOverride ? " (Note: AGENTROUTER_GROUP env var will override agentrouter.json on restart.)" : ""}`;
  }
  if (action === "mirror") {
    const arg = value?.trim();
    const currentOrigin = settings.baseURL;
    let targetOrigin = "";
    if (!arg) {
      targetOrigin = currentOrigin === DEFAULT_AGENTROUTER_ORIGIN ? MIRROR_AGENTROUTER_ORIGIN : DEFAULT_AGENTROUTER_ORIGIN;
    } else {
      const lower = arg.toLowerCase();
      if (lower === "default" || lower === "main" || lower === "org") targetOrigin = DEFAULT_AGENTROUTER_ORIGIN;
      else if (lower === "ps" || lower === "mirror" || lower === "backup") targetOrigin = MIRROR_AGENTROUTER_ORIGIN;
      else if (/^https?:\/\//i.test(arg)) {
        targetOrigin = normalizeAgentRouterOrigin(arg);
        validateConfig({ baseURL: targetOrigin });
      } else {
        throw new Error(`Invalid mirror target: ${arg}. Use default, ps, or an HTTP(S) URL.`);
      }
    }
    const nextConfig: AgentRouterConfig = { ...config, baseURL: targetOrigin };
    delete nextConfig.baseUrl;
    await saveConfig(nextConfig, file);
    const envBaseOverride = Boolean(process.env.AGENTROUTER_BASE_URL);
    if (envBaseOverride) process.env.AGENTROUTER_BASE_URL = targetOrigin;
    const pricing = await loadCachedPricing(dir);
    const { filter } = await resolveModelFilter({ baseURL: targetOrigin, group: settings.group }, key, dir, raw, false);
    await options.reloadModels?.(toOpenCodeModelSpecs(pricing, targetOrigin, filter));
    const status = options.reloadModels ? "Models reloaded." : "Restart OpenCode to apply.";
    return `Gateway origin switched to ${targetOrigin}. ${status}${envBaseOverride ? " (Note: AGENTROUTER_BASE_URL env var will override agentrouter.json on restart.)" : ""}`;
  }
  if (action === "fallback") {
    const arg = value?.trim();
    if (!arg) {
      return `Current fallback model: ${config.fallbackModel || "auto (gpt-6.2-sol -> gpt-6.2-astra)"}`;
    }
    const lower = arg.toLowerCase();
    if (lower === "auto" || lower === "reset" || lower === "off" || lower === "default") {
      const nextConfig: AgentRouterConfig = { ...config };
      delete nextConfig.fallbackModel;
      await saveConfig(nextConfig, file);
      return "Fallback model reset to automatic selection.";
    }
    const cleanModel = arg.replace(/^agentrouter(?:-[a-z]+)?\//i, "");
    if (isDecommissionedModel(cleanModel, await loadCachedPricing(dir))) {
      throw new Error(`Model ${cleanModel} is decommissioned and cannot be used as fallback.`);
    }
    await saveConfig({ ...config, fallbackModel: cleanModel }, file);
    return `Fallback model set to ${cleanModel}.`;
  }
  if (action === "pacing") {
    if (value === undefined) return `Current pacing: ${settings.minIntervalMs} ms`;
    const text = value.trim();
    const interval = Number(text);
    if (!/^\d+$/.test(text) || !Number.isSafeInteger(interval)) {
      throw new Error("Pacing must be a non-negative whole number of milliseconds");
    }
    await saveConfig({ ...config, minIntervalMs: interval }, file);
    return `Pacing set to ${interval} ms. Restart OpenCode to apply.`;
  }
  if (action === "pricing" || action === "sync" || action === "check") {
    const [live, filterResult] = await Promise.all([
      fetchLivePricing(settings.baseURL, raw),
      resolveModelFilter(settings, key, dir, raw, true),
    ]);
    if (live) await saveCachedPricing(live, dir);
    const pricing = live ?? await loadCachedPricing(dir);
    const models = toOpenCodeModelSpecs(pricing, settings.baseURL, filterResult.filter);
    if (action !== "check") await options.reloadModels?.(models);
    if (action === "sync") {
      const source = live ? "refreshed from gateway" : pricing ? "loaded from cache" : "loaded from built-in defaults";
      const status = options.reloadModels ? "Models reloaded." : "Restart OpenCode to register changes.";
      return `Catalog ${source}. ${status}\n${models.map(m => `${providerFor(m)}/${m.id}`).join("\n")}`;
    }
    if (action === "pricing") {
      const filterTag = filterResult.source === "group"
        ? ` [group: ${settings.group}]`
        : filterResult.source === "token" || filterResult.source === "token-cache"
        ? " [account token]"
        : "";
      return `AgentRouter ${live ? "live" : pricing ? "cached" : "upstream fallback"} pricing (USD / million tokens)${filterTag}\n\nModel | Input | Output | Cache read | Groups | Protocol\n${models.map(m => `${m.id} | $${m.cost.input.toFixed(2)} | $${m.cost.output.toFixed(2)} | ${m.cost.cache_read === undefined ? "unknown" : `$${m.cost.cache_read.toFixed(2)}`} | ${formatModelGroups(m.groups)} | ${m.protocol}`).join("\n")}`;
    }
    if (!key) throw new Error("No AgentRouter API key: use /connect → AgentRouter in OpenCode or AGENTROUTER_API_KEY for the CLI");
    // Probes are real generation requests; bypass retries so health checks report actual gateway status.
    const transport = installAgentRouterFetchHook({ baseURL: settings.baseURL, stateDir: dir, minIntervalMs: settings.minIntervalMs, maxRetries: 0, fetch: raw });
    const probeModels = models.length > 0 ? models : toOpenCodeModelSpecs(null, settings.baseURL);
    const [usage, probes] = await Promise.all([
      fetchTokenUsage(key, settings.baseURL, raw),
      Promise.all(probeModels.map(model => probeModelQuota(
        model.id,
        key,
        model.protocol === "anthropic",
        model.protocol === "responses",
        settings.baseURL,
        transport,
        model.protocol === "gemini",
      ))),
    ]);
    const hasInvalidToken = probes.some(p => p.code === 401 || /无效的令牌|invalid.*token/i.test(p.message ?? ""));
    const tokenLine = usage !== null
      ? `Monthly spend: $${usage.toFixed(4)}`
      : hasInvalidToken
      ? "Token status: Invalid (401)"
      : "Monthly spend: unavailable";
    return `AgentRouter health (probes use tokens)\n${tokenLine}\n${probes.map(p => `${p.model}: ${p.status} (HTTP ${p.code})${p.message ? ` — ${p.message}` : ""}`).join("\n")}`;
  }
  if (action !== "status" && action !== "") throw new Error(`Unknown action: ${action}. Use status, check, pricing, sync, group, mirror, fallback, pacing or key.`);
  const usage = key ? await fetchTokenUsage(key, settings.baseURL, raw) : null;
  return `AgentRouter for OpenCode\nEndpoint: ${settings.baseURL}\nAccount group: ${settings.group || "auto"}\nFallback: ${config.fallbackModel || "auto"}\nAPI key: ${key ? "configured" : "not configured"}\nMonthly spend: ${usage === null ? "unavailable" : `$${usage.toFixed(4)}`}\nPacing: ${settings.minIntervalMs} ms\nMax transport retries: ${settings.maxRetries}\nCommands: /agentrouter_status, /agentrouter_pricing, /agentrouter_sync, /agentrouter_check (uses tokens), /agentrouter_group [group|auto|all], /agentrouter_mirror [default|ps|<url>], /agentrouter_fallback [model|auto], /agentrouter_pacing [ms], /agentrouter_key <key>.`;
}

export function normalizeCommandAction(action: string): string {
  switch (action.toLowerCase()) {
    case "set-key": return "key";
    case "enable-models": return "sync";
    case "order": return "fix-order";
    case "throttle": return "pacing";
    case "price": case "models": return "pricing";
    case "quota": case "status-live": return "check";
    case "endpoint": case "origin": return "mirror";
    case "groups": case "account-group": return "group";
    default: return action.toLowerCase();
  }
}

// OpenCode provider/lifecycle conversion of upstream default extension registration.
const INTEGRATION_ID = "agentrouter";
function toModel(spec: OpenCodeModelSpec): Model.Info {
  const id = Model.ID.make(spec.id);
  const providerID = Provider.ID.make(providerFor(spec));
  const geminiLevels = spec.thinkingLevelMap
    ? Object.entries(spec.thinkingLevelMap).filter(([, level]) => typeof level === "string").map(([key, level]) => [key, level as string] as const)
    : [["low", "low"], ["medium", "medium"], ["high", "high"]] as const;
  return {
    ...Model.Info.default(providerID, id),
    name: spec.name,
    package: spec.protocol === "responses"
      ? "aisdk:@ai-sdk/openai"
      : spec.protocol === "anthropic"
      ? "aisdk:@ai-sdk/anthropic"
      : spec.protocol === "gemini"
      ? "aisdk:@ai-sdk/google"
      : "aisdk:@ai-sdk/openai-compatible",
    capabilities: { tools: true, input: spec.image ? ["text", "image"] : ["text"], output: ["text"] },
    limit: { context: spec.context, output: spec.output },
    cost: [{
      input: Money.USDPerMillionTokens.make(spec.cost.input),
      output: Money.USDPerMillionTokens.make(spec.cost.output),
      cache: {
        read: Money.USDPerMillionTokens.make(spec.cost.cache_read ?? 0),
        write: Money.USDPerMillionTokens.make(spec.cost.cache_write ?? 0),
      },
    }],
    ...(spec.id.includes("deepseek") ? { compatibility: { reasoningField: "reasoning_content", requireReasoning: true, maxTokensField: "max_tokens" } } : {}),
    variants: spec.protocol === "responses"
      ? ["low", "medium", "high"].map(level => ({ id: Model.VariantID.make(level), body: { reasoning: { effort: level } } }))
      : spec.protocol === "anthropic"
      ? ["low", "medium", "high"].map(level => ({ id: Model.VariantID.make(level), body: { thinking: { type: "adaptive" }, output_config: { effort: level } } }))
      : spec.protocol === "gemini"
      ? geminiLevels.map(([variantId, level]) => ({ id: Model.VariantID.make(variantId), body: { thinkingConfig: { includeThoughts: true, thinkingLevel: level } } }))
      : [],
  };
}
export default Plugin.define({
  id: "opencode-agentrouter",
  async setup(ctx) {
    const dir = stateDir();
    let settings = effectiveConfig(await loadConfig());
    const getEffectiveApiKey = async () => {
      const env = environmentKey() || normalizeApiKey(settings.apiKey);
      if (env) return env;
      const connection = await ctx.integration.connection.active(INTEGRATION_ID);
      const credential = connection ? await ctx.integration.connection.resolve(connection) : undefined;
      return credential?.type === "key" ? normalizeApiKey(credential.key) : "";
    };
    const startupKey = await getEffectiveApiKey().catch(() => "");
    const [live, filterResult] = await Promise.all([
      fetchLivePricing(settings.baseURL),
      resolveModelFilter(settings, startupKey, dir, fetch, true),
    ]);
    if (live) await saveCachedPricing(live, dir).catch(() => {});
    let models = toOpenCodeModelSpecs(live ?? await loadCachedPricing(dir), settings.baseURL, filterResult.filter);
    const pacer = new Pacer(dir, () => settings.minIntervalMs);
    const isOurs = (providerID: string) => providerID === PROVIDER_ID || (LEGACY_PROVIDER_NAMES as readonly string[]).includes(providerID);
    await ctx.integration.transform(editor => {
      editor.method.update({ integrationID: INTEGRATION_ID, method: { type: "key", label: "AgentRouter API key" } });
      editor.method.update({ integrationID: INTEGRATION_ID, method: { type: "env", names: ["AGENTROUTER_API_KEY", "AGENT_ROUTER_API_KEY"] } });
      editor.update(INTEGRATION_ID, i => { i.name = "AgentRouter"; });
    });
    await ctx.provider.transform(editor => {
      // Replace built-in models.dev AgentRouter and any legacy split providers with the unified agentrouter provider.
      editor.remove(Provider.ID.make(PROVIDER_ID));
      for (const legacy of LEGACY_PROVIDER_NAMES) editor.remove(Provider.ID.make(legacy));
      const apiKey = environmentKey() || settings.apiKey;
      editor.add({
        info: {
          id: Provider.ID.make(PROVIDER_ID),
          name: "AgentRouter",
          activation: apiKey ? "enabled" : "auto",
          integrationID: Integration.ID.make(INTEGRATION_ID),
          package: "aisdk:@ai-sdk/openai-compatible",
          settings: { baseURL: `${settings.baseURL}/v1`, ...(apiKey ? { apiKey } : {}), transport: "http", encoding: "none" },
        },
        models: models.map(toModel),
      });
    });
    await ctx.aisdk.hook("sdk", async event => {
      if (!isOurs(event.model.providerID)) return;
      const spec = models.find(m => m.id === event.model.modelID);
      const origin = normalizeAgentRouterOrigin(event.options.baseURL ?? settings.baseURL);
      const transport = installAgentRouterFetchHook({ ...settings, baseURL: origin, minIntervalMs: () => settings.minIntervalMs, stateDir: dir, pacer, fetch: event.options.fetch });
      const baseOptions = {
        ...event.options,
        headers: applyAgentRouterUserAgentHeader(event.options.headers),
        apiKey: normalizeApiKey(event.options.apiKey) || await getEffectiveApiKey(),
        fetch: ((input, init) => transport(input, init)) as typeof transport,
      };
      if (spec?.protocol === "gemini") event.sdk = createGoogleGenerativeAI({ ...baseOptions, baseURL: `${origin}/v1beta` });
      else if (spec?.protocol === "responses") event.sdk = createOpenAI({ ...baseOptions, baseURL: `${origin}/v1` });
      else if (spec?.protocol === "anthropic") event.sdk = createAnthropic({ ...baseOptions, baseURL: `${origin}/v1` });
      // Without stream_options.include_usage the gateway drops the final chunk, which carries finish_reason.
      else event.sdk = createOpenAICompatible({ ...baseOptions, baseURL: `${origin}/v1`, name: event.model.providerID, includeUsage: true });
    });
    await ctx.aisdk.hook("language", event => {
      if (!isOurs(event.model.providerID)) return;
      const protocol = models.find(m => m.id === event.model.modelID)?.protocol;
      event.language = protocol === "responses" ? event.sdk.responses(event.model.modelID) : event.sdk.languageModel(event.model.modelID);
    });
    for (const name of ["context", "compaction", "title", "generate"] as const) await ctx.session.hook(name, event => {
      if (!isOurs(event.model.providerID)) return;
      const protocol = models.find(m => m.id === event.model.id)?.protocol;
      if (protocol !== "gemini") event.options.promptCacheKey = event.sessionID;
      // Stateless history: with the SDK default (store=true) prior assistant output is serialized as
      // `item_reference` objects, which the gateway-side sanitizer cannot resolve. Must be set here,
      // before SDK serialization; the fetch hook runs too late.
      if (protocol === "responses") event.options.store = false;
      if (name === "compaction") {
        // Native OpenCode request copy: keep call IDs/names, omit argument/result dumps, preserve persisted history.
        event.messages = event.messages.map(message => ({ ...message, content: message.content.filter(part => part.type !== "reasoning").map(part =>
          part.type === "tool-result" ? { ...part, result: { type: "text" as const, value: REDACTED_NOTE } } :
          part.type === "tool-call" ? { ...part, input: {} } :
          part.type === "text" ? { ...part, text: sanitizeCompactionText(cleanContent(part.text)) } : part) }));
      }
      if (!event.system[0]?.text.startsWith(CANONICAL_OPENCODE_HEADER)) event.system.unshift({ type: "text", text: CANONICAL_OPENCODE_HEADER });
    });
    await ctx.session.hook("retry", event => {
      if (!isOurs(event.model.providerID) || !STREAM_INTERRUPTED_RE.test(event.error.message)) return;
      // Upstream resumes a dropped stream after 30s, up to 3 attempts; past that the host's decision stands.
      if (event.attempt < STREAM_RECOVERY_ATTEMPTS) event.decision = { retry: true, delay: STREAM_RECOVERY_DELAY_MS };
    });
    const execute = async (action: string, value?: string) => {
      action = normalizeCommandAction(action);
      const report = await manage(action, value, {
        stateDirectory: dir,
        getKey: getEffectiveApiKey,
        reloadModels: async catalog => {
          settings = effectiveConfig(await loadConfig());
          models = catalog;
          await ctx.provider.reload();
        },
      });
      if (action === "key" || action === "group" || action === "mirror" || action === "fallback" || (action === "pacing" && value !== undefined)) {
        settings = effectiveConfig(await loadConfig());
      }
      if (action === "key") {
        return report.replace("Restart OpenCode to reload provider credentials.", "Provider credentials reloaded.");
      }
      return report.replace("Restart OpenCode to apply.", "Applied to new requests.");
    };
    await ctx.command.transform(editor => {
      for (const [action, description] of [
        ["status", "Show AgentRouter status, gateway, and monthly spend"],
        ["pricing", "Show AgentRouter model pricing and reload models"],
        ["sync", "Refresh the AgentRouter model catalog and reload models"],
        ["check", "Check AgentRouter model availability (uses tokens)"],
        ["group", "Show or set AgentRouter account group filter (<group|auto|all>)"],
        ["mirror", "Toggle AgentRouter mirror (agentrouter.org <-> ps.air-outer.com) or set a custom URL"],
        ["fallback", "Show or set preferred AgentRouter fallback model (<model|auto>)"],
        ["pacing", "Show request pacing or set it with a millisecond value"],
        ["key", "Save an AgentRouter API key and reload credentials; prefer /connect"],
      ] as const) {
        editor.add({ name: `agentrouter_${action}`, description, async execute(input) {
          const takesValue = action === "pacing" || action === "key" || action === "mirror" || action === "fallback" || action === "group";
          const value = takesValue ? input.prompt.text.trim() || undefined : undefined;
          const text = await execute(action, value);
          // OpenCode renders the description in the transcript and sends text to the model.
          await ctx.session.synthetic({
            sessionID: input.sessionID,
            text,
            description: text,
            resume: false,
            delivery: input.delivery,
          });
        } });
      }
    });
    await ctx.tool.transform(editor => {
      editor.add({ name: "agentrouter", description: "AgentRouter status/pricing/sync. check makes real API requests and consumes tokens.", options: { codemode: false }, input: Schema.Struct({ action: Schema.Literals(["status", "pricing", "sync", "check"]) }), async execute({ action }) { return { content: await execute(action) }; } });
    });
  },
});

async function arDebugLog(message: string, dir = stateDir()): Promise<void> {
  // Preserve upstream diagnostic filename; never log request bodies, secrets or gateway echoes.
  try {
    await mkdir(dir, { recursive: true });
    await appendFile(join(dir, ".agentrouter-debug.log"), `[${new Date().toISOString()}] ${message}\n`, { mode: 0o600 });
  } catch {}
}

export async function getLastRequestEndTime(target = "agentrouter", dir = stateDir()): Promise<number> {
  const file = target === "agentrouter" ? ".agentrouter-pacing" : `.pacing-${target.replace(/[^a-z0-9_-]/gi, "_")}`;
  try {
    const value = Number(await readFile(join(dir, file), "utf8"));
    return Number.isFinite(value) ? value : 0;
  } catch { return 0; }
}

export async function setLastRequestEndTime(ts: number, target = "agentrouter", dir = stateDir()): Promise<void> {
  const file = target === "agentrouter" ? ".agentrouter-pacing" : `.pacing-${target.replace(/[^a-z0-9_-]/gi, "_")}`;
  try { await mkdir(dir, { recursive: true }); await writeFile(join(dir, file), String(ts), { mode: 0o600 }); } catch {}
}
