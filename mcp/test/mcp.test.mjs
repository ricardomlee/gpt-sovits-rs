import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  DEFAULT_TIMEOUT_SECS,
  DEFAULT_URL,
  normalizeBaseUrl,
  PACKAGE_NAME,
  PACKAGE_VERSION,
  parseCliArgs,
  validateApiKey,
} from "../src/config.mjs";
import { createTtsClient, inferAudioFormat, validateWavBytes } from "../src/http.mjs";
import { resolvePlayerCommand } from "../src/player.mjs";
import { createMessageHandler, SUPPORTED_PROTOCOL_VERSIONS } from "../src/server.mjs";
import { createToolExecutor, TOOL_DEFINITIONS } from "../src/tools.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BIN_PATH = path.resolve(__dirname, "../bin/gpt-sovits-mcp.mjs");

function makeMinimalWav(sampleCount = 16) {
  const dataBytes = sampleCount * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(32000, 24); // sample rate
  buf.writeUInt32LE(64000, 28); // byte rate
  buf.writeUInt16LE(2, 32); // block align
  buf.writeUInt16LE(16, 34); // bits per sample
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  return buf;
}

async function startMockServer(handler) {
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) {
      chunks.push(chunk);
    }
    const rawBody = Buffer.concat(chunks).toString("utf8");
    const jsonBody = rawBody ? JSON.parse(rawBody) : null;
    await handler(req, res, jsonBody);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () => new Promise((resolve, reject) => server.close((err) => (err ? reject(err) : resolve()))),
  };
}

test("config validates URLs, API keys, and CLI precedence", () => {
  assert.equal(normalizeBaseUrl("http://127.0.0.1:9880///"), "http://127.0.0.1:9880");
  assert.equal(normalizeBaseUrl("https://tts.example.com/prefix/"), "https://tts.example.com/prefix");
  assert.throws(() => normalizeBaseUrl("ftp://127.0.0.1:9880"), /http:\/\/ or https:\/\//);
  assert.throws(() => normalizeBaseUrl("http://user:pass@127.0.0.1:9880"), /credentials/);
  assert.throws(() => normalizeBaseUrl("http://127.0.0.1:9880/?x=1"), /query string/);

  assert.equal(validateApiKey(""), null);
  assert.equal(validateApiKey("secret-123"), "secret-123");
  assert.throws(() => validateApiKey(" secret "), /whitespace/);
  assert.throws(() => validateApiKey("bad\nkey"), /control characters/);

  const defaults = parseCliArgs([], {});
  assert.equal(defaults.command, "serve");
  assert.equal(defaults.config.baseUrl, DEFAULT_URL);
  assert.equal(defaults.config.timeoutMs, DEFAULT_TIMEOUT_SECS * 1000);
  assert.equal(defaults.config.defaultVoice, null);

  const overridden = parseCliArgs(
    ["--check", "--url", "http://127.0.0.1:9881/", "--voice=demo", "--timeout", "45", "--player", "/bin/true"],
    { TTS_URL: "http://127.0.0.1:9999", GPT_SOVITS_API_KEY: "k1" },
  );
  assert.equal(overridden.command, "check");
  assert.equal(overridden.config.baseUrl, "http://127.0.0.1:9881");
  assert.equal(overridden.config.defaultVoice, "demo");
  assert.equal(overridden.config.timeoutMs, 45_000);
  assert.equal(overridden.config.apiKey, "k1");
  assert.equal(overridden.config.player, "/bin/true");

  const speakArgs = parseCliArgs(
    ["--speak", "Build done.", "--language", "en", "--speed=1.2", "--fast", "--save", "out.wav"],
    {},
  );
  assert.equal(speakArgs.command, "speak");
  assert.deepEqual(speakArgs.speakOptions, {
    text: "Build done.",
    language: "en",
    speed: 1.2,
    fast: true,
    savePath: "out.wav",
  });

  const speakStdin = parseCliArgs(["--speak", "--fast"], {});
  assert.equal(speakStdin.command, "speak");
  assert.equal(speakStdin.speakOptions.text, null);
  assert.equal(speakStdin.speakOptions.fast, true);

  assert.throws(() => parseCliArgs(["--speak", "hi", "--speed", "9"], {}), /0.25 and 4.0/);
});

test("audio format inference and WAV validation", () => {
  assert.equal(inferAudioFormat("out.wav"), "wav");
  assert.equal(inferAudioFormat("out.mp3"), "mp3");
  assert.equal(inferAudioFormat("out.opus"), "opus");
  assert.equal(inferAudioFormat("out.ogg"), "opus");
  assert.equal(inferAudioFormat("out.pcm"), "pcm");
  assert.equal(inferAudioFormat("out.bin", "mp3"), "mp3");
  assert.throws(() => inferAudioFormat("out.flac", "flac"), /Unsupported format/);

  assert.doesNotThrow(() => validateWavBytes(makeMinimalWav()));
  assert.throws(() => validateWavBytes(Buffer.from("short")), /truncated/);
  assert.throws(() => validateWavBytes(Buffer.alloc(64, 0x41)), /RIFF\/WAVE/);
});

test("player command resolution covers macOS, Linux, Windows, and custom player", () => {
  const custom = resolvePlayerCommand("/tmp/a.wav", { customPlayer: "/usr/local/bin/myplay" });
  assert.equal(custom.command, "/usr/local/bin/myplay");
  assert.deepEqual(custom.args, ["/tmp/a.wav"]);

  const mac = resolvePlayerCommand("/tmp/a.wav", { platform: "darwin" });
  assert.equal(mac.command, "afplay");
  assert.deepEqual(mac.args, ["/tmp/a.wav"]);

  const win = resolvePlayerCommand("C:\\tmp\\a'b.wav", { platform: "win32" });
  assert.equal(win.command, "powershell.exe");
  assert.equal(win.env.GPT_SOVITS_PLAY_PATH, "C:\\tmp\\a'b.wav");
  assert.ok(!win.args.join(" ").includes("a'b.wav"));

  const linux = resolvePlayerCommand("/tmp/a.wav", {
    platform: "linux",
    hasCommand: (name) => name === "aplay",
  });
  assert.equal(linux.command, "aplay");
  assert.deepEqual(linux.args, ["-q", "/tmp/a.wav"]);

  assert.throws(
    () => resolvePlayerCommand("/tmp/a.wav", { platform: "linux", hasCommand: () => false }),
    /No supported local WAV player/,
  );
});

test("HTTP client and tools handle auth, auto-voice, playback, and atomic save", async () => {
  const requests = [];
  const wav = makeMinimalWav();
  const mock = await startMockServer(async (req, res, body) => {
    requests.push({ method: req.method, url: req.url, auth: req.headers.authorization, body });
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "text/plain" });
      res.end("OK");
      return;
    }
    if (req.headers.authorization !== "Bearer test-secret") {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid api key" }));
      return;
    }
    if (req.url === "/status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          status: "ready",
          busy: false,
          queued_requests: 0,
          cached_pipelines: 1,
          pipeline_cache_capacity: 2,
        }),
      );
      return;
    }
    if (req.url === "/voices?models=true") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          voices: ["demo"],
          models: { demo: { version: "v5Turbo", sample_rate: 48000 } },
        }),
      );
      return;
    }
    if (req.url === "/tts") {
      res.writeHead(200, {
        "Content-Type": "audio/wav",
        "x-tts-duration-s": "1.250",
        "x-tts-sample-rate": "48000",
      });
      res.end(wav);
      return;
    }
    if (req.url === "/v1/audio/speech") {
      res.writeHead(200, {
        "Content-Type": "audio/mpeg",
        "x-tts-duration-s": "1.500",
        "x-tts-sample-rate": "48000",
      });
      res.end(Buffer.from("ID3-mock-mp3"));
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "gpt-sovits-mcp-test-"));
  try {
    const client = createTtsClient({
      baseUrl: mock.baseUrl,
      apiKey: "test-secret",
      defaultVoice: null,
      timeoutMs: 10_000,
      player: null,
    });
    const playedPaths = [];
    const executeTool = createToolExecutor(client, {
      playWav: async (wavPath) => {
        const stat = await fs.stat(wavPath);
        assert.equal(stat.size, wav.byteLength);
        playedPaths.push(wavPath);
        return { player: "mock-player" };
      },
    });

    const serviceText = await executeTool("check_service", {});
    assert.match(serviceText, /Health: OK/);
    assert.match(serviceText, /demo \(v5Turbo, 48000 Hz, auto-selected\)/);

    const voicesText = await executeTool("list_voices", {});
    assert.match(voicesText, /Available voices/);
    assert.match(voicesText, /demo/);

    const speakText = await executeTool("speak", {
      text: "Hello world.",
      fast: true,
      speed: 1.1,
    });
    assert.match(speakText, /Played speech via mock-player/);
    assert.match(speakText, /voice=demo/);
    assert.equal(playedPaths.length, 1);
    await assert.rejects(() => fs.stat(playedPaths[0]), { code: "ENOENT" });

    const savedWav = path.join(tempDir, "kept.wav");
    const speakSaved = await executeTool("speak", {
      text: "Keep this clip.",
      save_path: savedWav,
    });
    assert.match(speakSaved, /saved to/);
    assert.deepEqual(await fs.readFile(savedWav), wav);

    let failedTempPath = null;
    const failingTool = createToolExecutor(client, {
      playWav: async (wavPath) => {
        failedTempPath = wavPath;
        throw new Error("audio device busy");
      },
    });
    await assert.rejects(() => failingTool("speak", { text: "Oops" }), /audio device busy/);
    assert.ok(failedTempPath);
    await assert.rejects(() => fs.stat(failedTempPath), { code: "ENOENT" });

    const outMp3 = path.join(tempDir, "nested", "reply.mp3");
    const synthText = await executeTool("synthesize_speech", {
      text: "你好世界",
      output_path: outMp3,
      language: "zh",
      seed: 42,
    });
    assert.match(synthText, /format=mp3/);
    assert.equal(await fs.readFile(outMp3, "utf8"), "ID3-mock-mp3");

    const speechReq = requests.find((r) => r.url === "/v1/audio/speech");
    assert.deepEqual(speechReq.body, {
      model: "tts-1",
      voice: "demo",
      input: "你好世界",
      response_format: "mp3",
      text_language: "zh",
      seed: 42,
    });

    // Unauthorized error surfaces actionable API key hint
    const unauthClient = createTtsClient({
      baseUrl: mock.baseUrl,
      apiKey: null,
      defaultVoice: "demo",
      timeoutMs: 10_000,
      player: null,
    });
    await assert.rejects(() => unauthClient.listVoices(), /401 Unauthorized.*GPT_SOVITS_API_KEY/);
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true });
    await mock.close();
  }
});

test("multiple voices require explicit voice or GPT_SOVITS_VOICE", async () => {
  const mock = await startMockServer(async (req, res) => {
    if (req.url === "/voices?models=true") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ voices: ["alice", "bob"], models: {} }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  try {
    const client = createTtsClient({
      baseUrl: mock.baseUrl,
      apiKey: null,
      defaultVoice: null,
      timeoutMs: 10_000,
      player: null,
    });
    await assert.rejects(
      () => client.resolveVoice(undefined),
      /Multiple voices are available \(alice, bob\)/,
    );
  } finally {
    await mock.close();
  }
});

test("JSON-RPC message handler negotiates protocol and handles tool errors", async () => {
  const handle = createMessageHandler(async (name) => {
    if (name === "list_voices") return "- demo";
    throw new Error("synthetic failure");
  });

  const init = await handle({
    jsonrpc: "2.0",
    id: 1,
    method: "initialize",
    params: { protocolVersion: "2024-11-05" },
  });
  assert.equal(init.result.protocolVersion, "2024-11-05");
  assert.equal(init.result.serverInfo.name, PACKAGE_NAME);
  assert.equal(init.result.serverInfo.version, PACKAGE_VERSION);
  assert.ok(init.result.instructions.includes("speak"));

  const initUnknown = await handle({
    jsonrpc: "2.0",
    id: 2,
    method: "initialize",
    params: { protocolVersion: "1999-01-01" },
  });
  assert.equal(initUnknown.result.protocolVersion, SUPPORTED_PROTOCOL_VERSIONS[0]);

  assert.equal(await handle({ jsonrpc: "2.0", method: "notifications/initialized" }), null);

  const list = await handle({ jsonrpc: "2.0", id: 3, method: "tools/list" });
  assert.equal(list.result.tools.length, TOOL_DEFINITIONS.length);

  const failedCall = await handle({
    jsonrpc: "2.0",
    id: 4,
    method: "tools/call",
    params: { name: "speak", arguments: { text: "hi" } },
  });
  assert.equal(failedCall.result.isError, true);
  assert.match(failedCall.result.content[0].text, /synthetic failure/);

  const unknownTool = await handle({
    jsonrpc: "2.0",
    id: 5,
    method: "tools/call",
    params: { name: "nonexistent", arguments: {} },
  });
  assert.equal(unknownTool.error.code, -32602);
});

test("end-to-end stdio MCP subprocess and --check CLI", async () => {
  const wav = makeMinimalWav();
  const mock = await startMockServer(async (req, res) => {
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "text/plain" });
      res.end("OK");
    } else if (req.url === "/status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ready", busy: false, queued_requests: 0 }));
    } else if (req.url === "/voices?models=true") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ voices: ["demo"], models: { demo: { version: "v2", sample_rate: 32000 } } }));
    } else if (req.url === "/v1/audio/speech") {
      res.writeHead(200, {
        "Content-Type": "audio/wav",
        "x-tts-duration-s": "0.500",
        "x-tts-sample-rate": "32000",
      });
      res.end(wav);
    } else {
      res.writeHead(404);
      res.end();
    }
  });

  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "gpt-sovits-mcp-e2e-"));
  try {
    // 1. --check CLI
    const checkOut = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [BIN_PATH, "--check", "--url", mock.baseUrl], {
        stdio: ["ignore", "pipe", "pipe"],
      });
      let stdout = "";
      let stderr = "";
      child.stdout.on("data", (d) => (stdout += d));
      child.stderr.on("data", (d) => (stderr += d));
      child.on("close", (code) => {
        if (code !== 0) reject(new Error(`--check failed (${code}): ${stderr}`));
        else resolve(stdout);
      });
    });
    assert.match(checkOut, /Health: OK/);
    assert.match(checkOut, /demo \(v2, 32000 Hz, auto-selected\)/);

    // 2. stdio MCP session
    const outWav = path.join(tempDir, "e2e.wav");
    const responses = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [BIN_PATH, "--url", mock.baseUrl], {
        stdio: ["pipe", "pipe", "pipe"],
      });
      let stdout = "";
      let stderr = "";
      child.stdout.on("data", (d) => (stdout += d));
      child.stderr.on("data", (d) => (stderr += d));
      child.on("close", (code) => {
        if (code !== 0) {
          reject(new Error(`MCP server exited ${code}: ${stderr}`));
          return;
        }
        const lines = stdout
          .trim()
          .split("\n")
          .filter(Boolean)
          .map((line) => JSON.parse(line));
        resolve(lines);
      });

      const send = (msg) => child.stdin.write(`${JSON.stringify(msg)}\n`);
      send({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18" } });
      send({ jsonrpc: "2.0", method: "notifications/initialized" });
      send({ jsonrpc: "2.0", id: 2, method: "tools/list" });
      send({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: {
          name: "synthesize_speech",
          arguments: { text: "The rain has stopped.", output_path: outWav },
        },
      });
      child.stdin.end();
    });

    assert.equal(responses.length, 3);
    assert.equal(responses[0].id, 1);
    assert.equal(responses[0].result.protocolVersion, "2025-06-18");
    assert.equal(responses[1].id, 2);
    assert.deepEqual(
      responses[1].result.tools.map((t) => t.name),
      ["check_service", "list_voices", "speak", "synthesize_speech"],
    );
    assert.equal(responses[2].id, 3);
    assert.equal(responses[2].result.isError, undefined);
    assert.match(responses[2].result.content[0].text, /Saved speech to/);
    assert.deepEqual(await fs.readFile(outWav), wav);
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true });
    await mock.close();
  }
});

test("end-to-end --speak CLI plays via custom player from argument or stdin", async () => {
  const wav = makeMinimalWav();
  const ttsPayloads = [];
  const mock = await startMockServer(async (req, res, body) => {
    if (req.url === "/voices?models=true") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ voices: ["demo"], models: {} }));
    } else if (req.url === "/tts") {
      ttsPayloads.push(body);
      res.writeHead(200, {
        "Content-Type": "audio/wav",
        "x-tts-duration-s": "0.600",
        "x-tts-sample-rate": "32000",
      });
      res.end(wav);
    } else {
      res.writeHead(404);
      res.end();
    }
  });

  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "gpt-sovits-mcp-speak-"));
  try {
    const logFile = path.join(tempDir, "played.log");
    const mockPlayer = path.join(tempDir, "mock-player.sh");
    await fs.writeFile(
      mockPlayer,
      `#!/bin/sh\nprintf '%s\\n' "$1" >> "${logFile}"\n`,
      { mode: 0o755 },
    );

    const savedClip = path.join(tempDir, "hook.wav");
    const argOut = await new Promise((resolve, reject) => {
      const child = spawn(
        process.execPath,
        [
          BIN_PATH,
          "--speak",
          "Task finished.",
          "--url",
          mock.baseUrl,
          "--player",
          mockPlayer,
          "--fast",
          "--language",
          "en",
          "--speed",
          "1.1",
          "--save",
          savedClip,
        ],
        { stdio: ["ignore", "pipe", "pipe"] },
      );
      let stdout = "";
      let stderr = "";
      child.stdout.on("data", (d) => (stdout += d));
      child.stderr.on("data", (d) => (stderr += d));
      child.on("close", (code) => {
        if (code !== 0) reject(new Error(`--speak arg failed (${code}): ${stderr}`));
        else resolve(stdout);
      });
    });
    assert.match(argOut, /Played speech via/);
    assert.match(argOut, /saved to/);
    assert.deepEqual(await fs.readFile(savedClip), wav);

    const stdinOut = await new Promise((resolve, reject) => {
      const child = spawn(
        process.execPath,
        [BIN_PATH, "--speak", "--url", mock.baseUrl, "--player", mockPlayer],
        { stdio: ["pipe", "pipe", "pipe"] },
      );
      let stdout = "";
      let stderr = "";
      child.stdout.on("data", (d) => (stdout += d));
      child.stderr.on("data", (d) => (stderr += d));
      child.on("close", (code) => {
        if (code !== 0) reject(new Error(`--speak stdin failed (${code}): ${stderr}`));
        else resolve(stdout);
      });
      child.stdin.end("构建已经完成。\n");
    });
    assert.match(stdinOut, /Played speech via/);

    assert.equal(ttsPayloads.length, 2);
    assert.deepEqual(ttsPayloads[0], {
      voice: "demo",
      text: "Task finished.",
      text_language: "en",
      speed: 1.1,
      fast: true,
    });
    assert.deepEqual(ttsPayloads[1], {
      voice: "demo",
      text: "构建已经完成。",
    });
    const playedLog = (await fs.readFile(logFile, "utf8")).trim().split("\n");
    assert.equal(playedLog.length, 2);
    assert.equal(playedLog[0], savedClip);
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true });
    await mock.close();
  }
});
