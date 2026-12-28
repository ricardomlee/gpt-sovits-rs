import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";

import { inferAudioFormat, VALID_FORMATS, VALID_LANGUAGES, writeFileAtomic } from "./http.mjs";
import { detectPlayerLabel, playWavFile } from "./player.mjs";

export const TOOL_DEFINITIONS = [
  {
    name: "check_service",
    description:
      "Check whether the configured GPT-SoVITS-RS HTTP service is reachable, ready, and list its voices.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
  },
  {
    name: "list_voices",
    description:
      "List available voice profiles from the GPT-SoVITS-RS service along with detected model version and native sample rate.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: true,
    },
  },
  {
    name: "speak",
    description:
      "Synthesize speech with GPT-SoVITS-RS and play it immediately on the local speakers. Supports Chinese (zh), English (en), mixed text (auto), and inline Mandarin pinyin overrides like 字[pinyin+tone].",
    inputSchema: {
      type: "object",
      properties: {
        text: {
          type: "string",
          description:
            "Spoken text to synthesize. Rewrite dates, times, and currency into spoken words; pin ambiguous Mandarin polyphones as 字[pinyin+tone] (e.g. 重[chong2]新).",
        },
        voice: {
          type: "string",
          description:
            "Optional voice ID from list_voices. Omit to use GPT_SOVITS_VOICE or automatically pick the sole configured voice.",
        },
        language: {
          type: "string",
          enum: VALID_LANGUAGES,
          description: "Optional text language override (auto, zh, or en).",
        },
        speed: {
          type: "number",
          minimum: 0.25,
          maximum: 4.0,
          description: "Optional speaking rate multiplier (0.25 to 4.0).",
        },
        fast: {
          type: "boolean",
          description:
            "Optional low-latency fast sampling for v3, v4, and v5 models (may change timbre; ignored on v2).",
        },
        save_path: {
          type: "string",
          description: "Optional local path to keep the generated WAV file after playback.",
        },
      },
      required: ["text"],
      additionalProperties: false,
    },
    annotations: {
      readOnlyHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "synthesize_speech",
    description:
      "Synthesize speech with GPT-SoVITS-RS and save it atomically to a local audio file (WAV, MP3, Opus, or PCM).",
    inputSchema: {
      type: "object",
      properties: {
        text: {
          type: "string",
          description:
            "Spoken text to synthesize. Rewrite dates, times, and currency into spoken words; pin ambiguous Mandarin polyphones as 字[pinyin+tone].",
        },
        output_path: {
          type: "string",
          description:
            "Destination file path on disk (e.g. reply.wav, reply.mp3, reply.opus). Format is inferred from the extension when omitted.",
        },
        voice: {
          type: "string",
          description:
            "Optional voice ID from list_voices. Omit to use GPT_SOVITS_VOICE or automatically pick the sole configured voice.",
        },
        format: {
          type: "string",
          enum: VALID_FORMATS,
          description: "Optional audio format override (wav, mp3, opus, or pcm).",
        },
        language: {
          type: "string",
          enum: VALID_LANGUAGES,
          description: "Optional text language override (auto, zh, or en).",
        },
        speed: {
          type: "number",
          minimum: 0.25,
          maximum: 4.0,
          description: "Optional speaking rate multiplier (0.25 to 4.0).",
        },
        fast: {
          type: "boolean",
          description:
            "Optional low-latency fast sampling for v3, v4, and v5 models (may change timbre; ignored on v2).",
        },
        seed: {
          type: "integer",
          minimum: 0,
          description: "Optional non-negative integer seed for reproducible synthesis.",
        },
      },
      required: ["text", "output_path"],
      additionalProperties: false,
    },
    annotations: {
      readOnlyHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
];

function formatVoiceLines(voices, models, defaultVoice) {
  if (voices.length === 0) {
    return "No voices configured.";
  }
  return voices
    .map((id) => {
      const info = models?.[id];
      const details = [];
      if (info?.version) details.push(info.version);
      if (info?.sample_rate) details.push(`${info.sample_rate} Hz`);
      if (defaultVoice && id === defaultVoice) details.push("default");
      else if (!defaultVoice && voices.length === 1) details.push("auto-selected");
      return details.length > 0 ? `- ${id} (${details.join(", ")})` : `- ${id}`;
    })
    .join("\n");
}

function formatAudioMeta(result) {
  const parts = [`voice=${result.voice}`, `format=${result.format}`];
  if (result.durationSeconds !== null) parts.push(`duration=${result.durationSeconds.toFixed(2)}s`);
  if (result.sampleRate !== null) parts.push(`sample_rate=${result.sampleRate}Hz`);
  parts.push(`bytes=${result.bytes.byteLength}`);
  return parts.join(", ");
}

export function createToolExecutor(client, { playWav = playWavFile } = {}) {
  return async function executeTool(name, rawArgs) {
    const args = rawArgs && typeof rawArgs === "object" ? rawArgs : {};

    if (name === "check_service") {
      const health = await client.checkHealth();
      const status = await client.getStatus();
      const { voices, models } = await client.listVoices();
      const playerLabel = detectPlayerLabel({ customPlayer: client.config.player });
      const lines = [
        `Service: ${client.config.baseUrl}`,
        `Health: ${health.ok ? "OK" : `${health.statusCode} ${health.body}`}`,
        `Status: ${status.status ?? "unknown"} (busy=${Boolean(status.busy)}, queued=${status.queued_requests ?? 0}, cached_pipelines=${status.cached_pipelines ?? 0}/${status.pipeline_cache_capacity ?? 0})`,
        `Local player: ${playerLabel ?? "none detected (use synthesize_speech or set GPT_SOVITS_PLAYER)"}`,
        `Voices (${voices.length}):`,
        formatVoiceLines(voices, models, client.config.defaultVoice),
      ];
      return lines.join("\n");
    }

    if (name === "list_voices") {
      const { voices, models } = await client.listVoices();
      return [
        `Available voices on ${client.config.baseUrl} (${voices.length}):`,
        formatVoiceLines(voices, models, client.config.defaultVoice),
      ].join("\n");
    }

    if (name === "speak") {
      const result = await client.synthesizeWav({
        text: args.text,
        voice: args.voice,
        language: args.language,
        speed: args.speed,
        fast: args.fast,
      });

      const keepPath =
        typeof args.save_path === "string" && args.save_path.trim()
          ? args.save_path.trim()
          : null;
      let wavPath;
      let cleanupTemp = false;
      if (keepPath) {
        wavPath = await writeFileAtomic(keepPath, result.bytes);
      } else {
        wavPath = path.join(
          os.tmpdir(),
          `gpt-sovits-mcp-${process.pid}-${crypto.randomBytes(6).toString("hex")}.wav`,
        );
        await fs.writeFile(wavPath, result.bytes);
        cleanupTemp = true;
      }

      try {
        const playback = await playWav(wavPath, {
          customPlayer: client.config.player,
        });
        const suffix = keepPath ? `; saved to ${wavPath}` : "";
        return `Played speech via ${playback.player} (${formatAudioMeta(result)}${suffix}).`;
      } finally {
        if (cleanupTemp) {
          await fs.unlink(wavPath).catch(() => {});
        }
      }
    }

    if (name === "synthesize_speech") {
      if (typeof args.output_path !== "string" || !args.output_path.trim()) {
        throw new Error("`output_path` must be a non-empty file path");
      }
      const format = inferAudioFormat(args.output_path, args.format);
      const result = await client.synthesizeFormatted({
        text: args.text,
        voice: args.voice,
        format,
        language: args.language,
        speed: args.speed,
        fast: args.fast,
        seed: args.seed,
      });
      const savedPath = await writeFileAtomic(args.output_path.trim(), result.bytes);
      return `Saved speech to ${savedPath} (${formatAudioMeta(result)}).`;
    }

    const err = new Error(`Unknown tool: ${name}`);
    err.code = -32602;
    throw err;
  };
}
