import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

function commandExists(name, env = process.env, platform = process.platform) {
  if (!name) return false;
  if (name.includes("/") || name.includes("\\")) {
    return fs.existsSync(name);
  }
  const pathEnv = env.PATH || env.Path || "";
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  const exts =
    platform === "win32"
      ? (env.PATHEXT || ".EXE;.CMD;.BAT;.COM").split(";").filter(Boolean)
      : [""];

  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = path.join(dir, platform === "win32" ? `${name}${ext}` : name);
      try {
        fs.accessSync(candidate, fs.constants.X_OK);
        return true;
      } catch {
        // try next
      }
    }
  }
  return false;
}

export function resolvePlayerCommand(
  wavPath,
  {
    platform = process.platform,
    customPlayer = null,
    env = process.env,
    hasCommand = (name) => commandExists(name, env, platform),
  } = {},
) {
  if (customPlayer) {
    return {
      command: customPlayer,
      args: [wavPath],
      env: {},
      label: customPlayer,
    };
  }

  if (platform === "darwin") {
    return {
      command: "afplay",
      args: [wavPath],
      env: {},
      label: "afplay",
    };
  }

  if (platform === "win32") {
    return {
      command: "powershell.exe",
      args: [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "(New-Object System.Media.SoundPlayer $env:GPT_SOVITS_PLAY_PATH).PlaySync()",
      ],
      env: { GPT_SOVITS_PLAY_PATH: wavPath },
      label: "powershell.exe (SoundPlayer)",
    };
  }

  const linuxCandidates = [
    { command: "paplay", args: [wavPath], label: "paplay" },
    { command: "pw-play", args: [wavPath], label: "pw-play" },
    { command: "aplay", args: ["-q", wavPath], label: "aplay" },
    {
      command: "ffplay",
      args: ["-nodisp", "-autoexit", "-loglevel", "error", wavPath],
      label: "ffplay",
    },
  ];
  for (const candidate of linuxCandidates) {
    if (hasCommand(candidate.command)) {
      return { ...candidate, env: {} };
    }
  }

  throw new Error(
    "No supported local WAV player found (tried paplay, pw-play, aplay, ffplay). " +
      "Install pulseaudio-utils, pipewire-audio, alsa-utils, or ffmpeg, set GPT_SOVITS_PLAYER, " +
      "or use synthesize_speech to save an audio file instead.",
  );
}

export function detectPlayerLabel({
  platform = process.platform,
  customPlayer = null,
  env = process.env,
  hasCommand,
} = {}) {
  try {
    return resolvePlayerCommand("sample.wav", { platform, customPlayer, env, hasCommand }).label;
  } catch {
    return null;
  }
}

export function playWavFile(
  wavPath,
  {
    platform = process.platform,
    customPlayer = null,
    env = process.env,
    hasCommand,
    execFileImpl = execFile,
  } = {},
) {
  const spec = resolvePlayerCommand(wavPath, { platform, customPlayer, env, hasCommand });
  return new Promise((resolve, reject) => {
    execFileImpl(
      spec.command,
      spec.args,
      {
        env: { ...env, ...spec.env },
        windowsHide: true,
      },
      (err, _stdout, stderr) => {
        if (err) {
          const detail = stderr ? `: ${String(stderr).trim()}` : "";
          reject(
            new Error(
              `Local audio playback via ${spec.label} failed (${err.message}${detail}). ` +
                "You can set GPT_SOVITS_PLAYER or use synthesize_speech to save the audio file instead.",
            ),
          );
          return;
        }
        resolve({ player: spec.label });
      },
    );
  });
}
