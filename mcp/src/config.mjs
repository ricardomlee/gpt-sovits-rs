import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(
  fs.readFileSync(path.resolve(__dirname, "../package.json"), "utf8"),
);

export const PACKAGE_NAME = pkg.name;
export const PACKAGE_VERSION = pkg.version;
export const DEFAULT_URL = "http://127.0.0.1:9880";
export const DEFAULT_TIMEOUT_SECS = 180;

export function normalizeBaseUrl(raw) {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    throw new Error("Service URL must not be empty");
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch (err) {
    throw new Error(`Invalid service URL "${trimmed}": ${err.message}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Service URL must use http:// or https:// (got "${trimmed}")`);
  }
  if (parsed.username || parsed.password) {
    throw new Error("Service URL must not contain embedded credentials");
  }
  if (parsed.search || parsed.hash) {
    throw new Error("Service URL must not contain a query string or fragment");
  }
  return parsed.href.replace(/\/+$/, "");
}

export function validateApiKey(raw) {
  if (raw === undefined || raw === null || raw === "") {
    return null;
  }
  const value = String(raw);
  if (value.trim() !== value || /[\x00-\x1f\x7f]/.test(value)) {
    throw new Error(
      "GPT_SOVITS_API_KEY must not contain leading/trailing whitespace or control characters",
    );
  }
  return value;
}

export function parseTimeoutSecs(raw, fallback = DEFAULT_TIMEOUT_SECS) {
  if (raw === undefined || raw === null || raw === "") {
    return fallback;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 1 || !Number.isInteger(value)) {
    throw new Error(`Timeout must be a positive integer number of seconds (got "${raw}")`);
  }
  return value;
}

export function parseSpeed(raw) {
  if (raw === undefined || raw === null || raw === "") {
    return undefined;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0.25 || value > 4.0) {
    throw new Error(`Speed must be a finite number between 0.25 and 4.0 (got "${raw}")`);
  }
  return value;
}

export function parseCliArgs(argv, env = process.env) {
  let command = "serve";
  let urlRaw = env.GPT_SOVITS_URL || env.TTS_URL || DEFAULT_URL;
  let defaultVoice = env.GPT_SOVITS_VOICE || env.TTS_VOICE || null;
  let timeoutRaw = env.GPT_SOVITS_TIMEOUT_SECS;
  let player = env.GPT_SOVITS_PLAYER || null;
  let speakText = null;
  let language = undefined;
  let speedRaw = undefined;
  let fast = undefined;
  let savePath = undefined;

  const takeValue = (flag, index) => {
    const next = argv[index + 1];
    if (next === undefined || next.startsWith("-")) {
      throw new Error(`Missing value for ${flag}`);
    }
    return next;
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      command = "help";
    } else if (arg === "-v" || arg === "--version") {
      command = "version";
    } else if (arg === "--check") {
      command = "check";
    } else if (arg === "--speak") {
      command = "speak";
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith("-")) {
        speakText = next;
        i += 1;
      }
    } else if (arg.startsWith("--speak=")) {
      command = "speak";
      speakText = arg.slice("--speak=".length);
    } else if (arg === "--url") {
      urlRaw = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--url=")) {
      urlRaw = arg.slice("--url=".length);
    } else if (arg === "--voice") {
      defaultVoice = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--voice=")) {
      defaultVoice = arg.slice("--voice=".length);
    } else if (arg === "--timeout") {
      timeoutRaw = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--timeout=")) {
      timeoutRaw = arg.slice("--timeout=".length);
    } else if (arg === "--player") {
      player = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--player=")) {
      player = arg.slice("--player=".length);
    } else if (arg === "--language") {
      language = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--language=")) {
      language = arg.slice("--language=".length);
    } else if (arg === "--speed") {
      speedRaw = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--speed=")) {
      speedRaw = arg.slice("--speed=".length);
    } else if (arg === "--fast") {
      fast = true;
    } else if (arg === "--save") {
      savePath = takeValue(arg, i);
      i += 1;
    } else if (arg.startsWith("--save=")) {
      savePath = arg.slice("--save=".length);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  if (command === "help" || command === "version") {
    return { command };
  }

  const baseUrl = normalizeBaseUrl(urlRaw);
  const apiKey = validateApiKey(env.GPT_SOVITS_API_KEY);
  const timeoutMs = parseTimeoutSecs(timeoutRaw) * 1000;
  const trimmedVoice = defaultVoice && defaultVoice.trim() ? defaultVoice.trim() : null;
  const trimmedPlayer = player && player.trim() ? player.trim() : null;
  const speed = parseSpeed(speedRaw);

  return {
    command,
    config: {
      baseUrl,
      apiKey,
      defaultVoice: trimmedVoice,
      timeoutMs,
      player: trimmedPlayer,
    },
    speakOptions:
      command === "speak"
        ? {
            text: speakText,
            language,
            speed,
            fast,
            savePath,
          }
        : undefined,
  };
}

export function formatHelp() {
  return [
    `${PACKAGE_NAME} — Model Context Protocol (MCP) server for GPT-SoVITS-RS`,
    "",
    "Usage:",
    "  gpt-sovits-mcp [options]                 Start the MCP server over stdio (default)",
    "  gpt-sovits-mcp --check [options]         Verify service connectivity, auth, and voices",
    "  gpt-sovits-mcp --speak [text] [options]  Speak text (or UTF-8 stdin) on local speakers",
    "  gpt-sovits-mcp --version                 Print version",
    "  gpt-sovits-mcp --help                    Print this help message",
    "",
    "Options:",
    `  --url <url>        Service base URL (default: ${DEFAULT_URL})`,
    "  --voice <id>       Default voice ID when callers omit voice",
    `  --timeout <secs>   HTTP timeout in seconds (default: ${DEFAULT_TIMEOUT_SECS})`,
    "  --player <cmd>     Custom local WAV player executable for speak()",
    "  --language <lang>  Text language override for --speak (auto, zh, en)",
    "  --speed <num>      Speaking rate override for --speak (0.25 to 4.0)",
    "  --fast             Enable fast sampling for --speak on v3/v4/v5 models",
    "  --save <path>      Keep the generated WAV file after --speak playback",
    "",
    "Environment variables:",
    "  GPT_SOVITS_URL / TTS_URL   Service base URL (production: 9880, Docker demo: 9881)",
    "  GPT_SOVITS_VOICE / TTS_VOICE  Default voice ID (auto-selected when only 1 voice exists)",
    "  GPT_SOVITS_API_KEY         Optional Bearer key matching the server",
    "  GPT_SOVITS_TIMEOUT_SECS    HTTP request timeout in seconds",
    "  GPT_SOVITS_PLAYER          Custom local WAV player executable",
  ].join("\n");
}
