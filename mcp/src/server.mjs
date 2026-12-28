import readline from "node:readline";

import { PACKAGE_NAME, PACKAGE_VERSION } from "./config.mjs";
import { TOOL_DEFINITIONS } from "./tools.mjs";

export const SUPPORTED_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"];

const SERVER_INSTRUCTIONS = [
  "GPT-SoVITS-RS provides local neural voice cloning and TTS for Chinese (zh), English (en), and mixed (auto) text.",
  "Use `speak` when the user wants to hear speech on their speakers immediately, or `synthesize_speech` to save WAV/MP3/Opus/PCM audio to disk.",
  "You can omit `voice` when a default is configured or only one voice exists; otherwise call `list_voices` first.",
  "Before speaking, rewrite dates, times, currency, and phone numbers into spoken words, and pin ambiguous Mandarin polyphones as `字[pinyin+tone]` (e.g. `重[chong2]新`, `行[hang2]长`).",
].join(" ");

function jsonRpcResult(id, result) {
  return { jsonrpc: "2.0", id, result };
}

function jsonRpcError(id, code, message) {
  return { jsonrpc: "2.0", id, error: { code, message } };
}

export function createMessageHandler(executeTool) {
  return async function handleMessage(message) {
    if (!message || typeof message !== "object" || Array.isArray(message)) {
      return jsonRpcError(null, -32600, "Invalid Request");
    }

    const { id, method, params } = message;
    const isNotification = id === undefined;

    if (typeof method !== "string") {
      return isNotification ? null : jsonRpcError(id ?? null, -32600, "Invalid Request: missing method");
    }

    if (method === "notifications/initialized" || method === "notifications/cancelled") {
      return null;
    }

    if (method === "initialize") {
      const requested = typeof params?.protocolVersion === "string" ? params.protocolVersion : "";
      const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.includes(requested)
        ? requested
        : SUPPORTED_PROTOCOL_VERSIONS[0];
      return jsonRpcResult(id ?? null, {
        protocolVersion,
        capabilities: {
          tools: {},
        },
        serverInfo: {
          name: PACKAGE_NAME,
          version: PACKAGE_VERSION,
        },
        instructions: SERVER_INSTRUCTIONS,
      });
    }

    if (method === "ping") {
      return jsonRpcResult(id ?? null, {});
    }

    if (method === "tools/list") {
      return jsonRpcResult(id ?? null, { tools: TOOL_DEFINITIONS });
    }

    if (method === "tools/call") {
      const toolName = params?.name;
      if (typeof toolName !== "string" || !toolName) {
        return jsonRpcError(id ?? null, -32602, "Invalid params: missing tool name");
      }
      if (!TOOL_DEFINITIONS.some((tool) => tool.name === toolName)) {
        return jsonRpcError(id ?? null, -32602, `Unknown tool: ${toolName}`);
      }
      try {
        const text = await executeTool(toolName, params?.arguments);
        return jsonRpcResult(id ?? null, {
          content: [{ type: "text", text }],
        });
      } catch (err) {
        return jsonRpcResult(id ?? null, {
          content: [{ type: "text", text: err?.message || String(err) }],
          isError: true,
        });
      }
    }

    if (isNotification) {
      return null;
    }

    return jsonRpcError(id, -32601, `Method not found: ${method}`);
  };
}

export function startStdioServer(executeTool, { input = process.stdin, output = process.stdout } = {}) {
  const handleMessage = createMessageHandler(executeTool);
  const rl = readline.createInterface({ input, crlfDelay: Infinity });

  const writeResponse = (payload) => {
    if (!payload) return;
    output.write(`${JSON.stringify(payload)}\n`);
  };

  let pending = Promise.resolve();

  rl.on("line", (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    pending = pending.then(async () => {
      let message;
      try {
        message = JSON.parse(trimmed);
      } catch {
        writeResponse(jsonRpcError(null, -32700, "Parse error"));
        return;
      }
      try {
        const reply = await handleMessage(message);
        writeResponse(reply);
      } catch (err) {
        writeResponse(
          jsonRpcError(
            message && typeof message === "object" && "id" in message ? message.id : null,
            -32603,
            err?.message || "Internal error",
          ),
        );
      }
    });
  });

  return new Promise((resolve) => {
    rl.on("close", () => {
      pending.finally(resolve);
    });
  });
}
