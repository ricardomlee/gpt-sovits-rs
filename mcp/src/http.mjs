import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

export const VALID_FORMATS = ["wav", "mp3", "opus", "pcm"];
export const VALID_LANGUAGES = ["auto", "zh", "en"];

export function inferAudioFormat(outputPath, explicitFormat) {
  if (explicitFormat !== undefined && explicitFormat !== null && explicitFormat !== "") {
    const normalized = String(explicitFormat).trim().toLowerCase();
    if (!VALID_FORMATS.includes(normalized)) {
      throw new Error(
        `Unsupported format "${explicitFormat}". Expected one of: ${VALID_FORMATS.join(", ")}`,
      );
    }
    return normalized;
  }
  const ext = path.extname(String(outputPath ?? "")).toLowerCase();
  if (ext === ".mp3") return "mp3";
  if (ext === ".opus" || ext === ".ogg") return "opus";
  if (ext === ".pcm") return "pcm";
  return "wav";
}

export function validateWavBytes(bytes) {
  if (!bytes || bytes.byteLength < 44) {
    throw new Error(
      `Service returned truncated WAV data (${bytes ? bytes.byteLength : 0} bytes)`,
    );
  }
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("Service response is not a valid RIFF/WAVE file");
  }
}

export async function writeFileAtomic(targetPath, bytes) {
  const resolved = path.resolve(targetPath);
  const dir = path.dirname(resolved);
  await fs.mkdir(dir, { recursive: true });
  const tempPath = path.join(
    dir,
    `.${path.basename(resolved)}.${process.pid}.${crypto.randomBytes(6).toString("hex")}.tmp`,
  );
  try {
    await fs.writeFile(tempPath, bytes);
    await fs.rename(tempPath, resolved);
    return resolved;
  } catch (err) {
    await fs.unlink(tempPath).catch(() => {});
    throw err;
  }
}

function authHeaders(apiKey, extra = {}) {
  const headers = { ...extra };
  if (apiKey) {
    headers.Authorization = `Bearer ${apiKey}`;
  }
  return headers;
}

function extractErrorDetail(text) {
  const trimmed = text.trim();
  if (!trimmed) return "";
  try {
    const parsed = JSON.parse(trimmed);
    if (typeof parsed?.error === "string") return parsed.error;
    if (typeof parsed?.error?.message === "string") return parsed.error.message;
    if (typeof parsed?.message === "string") return parsed.message;
  } catch {
    // plain text body
  }
  return trimmed.slice(0, 300);
}

async function fetchWithContext(fetchImpl, url, init, timeoutMs, baseUrl) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchImpl(url, {
      ...init,
      redirect: "error",
      signal: controller.signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      throw new Error(
        `Request to ${url} timed out after ${Math.round(timeoutMs / 1000)}s. ` +
          "Cold model loading or long text synthesis may need a higher GPT_SOVITS_TIMEOUT_SECS.",
      );
    }
    const causeCode = err?.cause?.code || err?.code || "";
    const hint =
      causeCode === "ECONNREFUSED" || /fetch failed/i.test(String(err?.message))
        ? ` Could not connect to GPT-SoVITS-RS at ${baseUrl}. ` +
          "Start the server with `gpt-sovits --http` (default port 9880) or set TTS_URL=http://127.0.0.1:9881 for the Docker demo."
        : "";
    throw new Error(`HTTP request to ${url} failed: ${err?.message || err}.${hint}`);
  } finally {
    clearTimeout(timer);
  }
}

async function formatHttpError(response, baseUrl) {
  const bodyText = await response.text().catch(() => "");
  const detail = extractErrorDetail(bodyText);
  if (response.status === 401) {
    return (
      `HTTP 401 Unauthorized from ${baseUrl}` +
      (detail ? `: ${detail}` : "") +
      ". Set GPT_SOVITS_API_KEY to match the server."
    );
  }
  if (response.status === 503) {
    return (
      `HTTP 503 Service Unavailable from ${baseUrl}` +
      (detail ? `: ${detail}` : "") +
      ". The inference queue timed out or the server is shutting down."
    );
  }
  return `HTTP ${response.status} from ${baseUrl}${detail ? `: ${detail}` : ""}`;
}

export function createTtsClient(config, { fetchImpl = globalThis.fetch } = {}) {
  const { baseUrl, apiKey, defaultVoice, timeoutMs } = config;

  async function checkHealth() {
    const response = await fetchWithContext(
      fetchImpl,
      `${baseUrl}/health`,
      { method: "GET" },
      Math.min(timeoutMs, 10_000),
      baseUrl,
    );
    const body = (await response.text().catch(() => "")).trim();
    return {
      ok: response.ok && body === "OK",
      statusCode: response.status,
      body,
    };
  }

  async function getStatus() {
    const response = await fetchWithContext(
      fetchImpl,
      `${baseUrl}/status`,
      {
        method: "GET",
        headers: authHeaders(apiKey, { Accept: "application/json" }),
      },
      Math.min(timeoutMs, 10_000),
      baseUrl,
    );
    if (!response.ok) {
      throw new Error(await formatHttpError(response, baseUrl));
    }
    return response.json();
  }

  async function listVoices() {
    const response = await fetchWithContext(
      fetchImpl,
      `${baseUrl}/voices?models=true`,
      {
        method: "GET",
        headers: authHeaders(apiKey, { Accept: "application/json" }),
      },
      Math.min(timeoutMs, 15_000),
      baseUrl,
    );
    if (!response.ok) {
      throw new Error(await formatHttpError(response, baseUrl));
    }
    const data = await response.json();
    const voices = Array.isArray(data?.voices) ? data.voices : [];
    const models = data?.models && typeof data.models === "object" ? data.models : {};
    return { voices, models };
  }

  async function resolveVoice(requestedVoice) {
    if (typeof requestedVoice === "string" && requestedVoice.trim()) {
      return requestedVoice.trim();
    }
    if (defaultVoice) {
      return defaultVoice;
    }
    const { voices } = await listVoices();
    if (voices.length === 1) {
      return voices[0];
    }
    if (voices.length === 0) {
      throw new Error(
        `No voices are configured on ${baseUrl}. Check the server's --voices-dir.`,
      );
    }
    throw new Error(
      `Multiple voices are available (${voices.join(", ")}). ` +
        "Pass the `voice` parameter or set GPT_SOVITS_VOICE.",
    );
  }

  function validateSynthesisInputs({ text, language, speed, seed }) {
    if (typeof text !== "string" || !text.trim()) {
      throw new Error("`text` must be a non-empty string");
    }
    if (language !== undefined && language !== null && language !== "") {
      if (!VALID_LANGUAGES.includes(language)) {
        throw new Error(
          `Unsupported language "${language}". Expected one of: ${VALID_LANGUAGES.join(", ")}`,
        );
      }
    }
    if (speed !== undefined && speed !== null) {
      if (typeof speed !== "number" || !Number.isFinite(speed) || speed < 0.25 || speed > 4.0) {
        throw new Error("`speed` must be a finite number between 0.25 and 4.0");
      }
    }
    if (seed !== undefined && seed !== null) {
      if (!Number.isInteger(seed) || seed < 0) {
        throw new Error("`seed` must be a non-negative integer");
      }
    }
  }

  async function synthesizeWav({ text, voice, language, speed, fast, seed }) {
    validateSynthesisInputs({ text, language, speed, seed });
    const resolvedVoice = await resolveVoice(voice);
    const payload = {
      voice: resolvedVoice,
      text: text.trim(),
    };
    if (language) payload.text_language = language;
    if (speed !== undefined) payload.speed = speed;
    if (fast !== undefined) payload.fast = Boolean(fast);
    if (seed !== undefined) payload.seed = seed;

    const response = await fetchWithContext(
      fetchImpl,
      `${baseUrl}/tts`,
      {
        method: "POST",
        headers: authHeaders(apiKey, {
          "Content-Type": "application/json",
          Accept: "audio/wav",
        }),
        body: JSON.stringify(payload),
      },
      timeoutMs,
      baseUrl,
    );
    if (!response.ok) {
      throw new Error(await formatHttpError(response, baseUrl));
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    validateWavBytes(bytes);
    return {
      bytes,
      voice: resolvedVoice,
      format: "wav",
      durationSeconds: parseOptionalNumber(response.headers.get("x-tts-duration-s")),
      sampleRate: parseOptionalNumber(response.headers.get("x-tts-sample-rate")),
    };
  }

  async function synthesizeFormatted({ text, voice, format, language, speed, fast, seed }) {
    validateSynthesisInputs({ text, language, speed, seed });
    const resolvedVoice = await resolveVoice(voice);
    const normalizedFormat = inferAudioFormat("", format);
    const payload = {
      model: "tts-1",
      voice: resolvedVoice,
      input: text.trim(),
      response_format: normalizedFormat,
    };
    if (language) payload.text_language = language;
    if (speed !== undefined) payload.speed = speed;
    if (fast !== undefined) payload.fast = Boolean(fast);
    if (seed !== undefined) payload.seed = seed;

    const response = await fetchWithContext(
      fetchImpl,
      `${baseUrl}/v1/audio/speech`,
      {
        method: "POST",
        headers: authHeaders(apiKey, {
          "Content-Type": "application/json",
        }),
        body: JSON.stringify(payload),
      },
      timeoutMs,
      baseUrl,
    );
    if (!response.ok) {
      throw new Error(await formatHttpError(response, baseUrl));
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.byteLength === 0) {
      throw new Error("Service returned empty audio bytes");
    }
    if (normalizedFormat === "wav") {
      validateWavBytes(bytes);
    }
    return {
      bytes,
      voice: resolvedVoice,
      format: normalizedFormat,
      durationSeconds: parseOptionalNumber(response.headers.get("x-tts-duration-s")),
      sampleRate: parseOptionalNumber(response.headers.get("x-tts-sample-rate")),
    };
  }

  return {
    config,
    checkHealth,
    getStatus,
    listVoices,
    resolveVoice,
    synthesizeWav,
    synthesizeFormatted,
  };
}

function parseOptionalNumber(raw) {
  if (!raw) return null;
  const num = Number(raw);
  return Number.isFinite(num) ? num : null;
}
