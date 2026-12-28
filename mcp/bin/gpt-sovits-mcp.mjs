#!/usr/bin/env node

import { formatHelp, PACKAGE_NAME, PACKAGE_VERSION, parseCliArgs } from "../src/config.mjs";
import { createTtsClient } from "../src/http.mjs";
import { startStdioServer } from "../src/server.mjs";
import { createToolExecutor } from "../src/tools.mjs";

async function readStdinText() {
  if (process.stdin.isTTY) {
    return "";
  }
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk, "utf8") : chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

async function main() {
  let parsed;
  try {
    parsed = parseCliArgs(process.argv.slice(2), process.env);
  } catch (err) {
    process.stderr.write(`error: ${err.message}\n`);
    process.exit(2);
  }

  if (parsed.command === "help") {
    process.stdout.write(`${formatHelp()}\n`);
    return;
  }

  if (parsed.command === "version") {
    process.stdout.write(`${PACKAGE_NAME} ${PACKAGE_VERSION}\n`);
    return;
  }

  const client = createTtsClient(parsed.config);
  const executeTool = createToolExecutor(client);

  if (parsed.command === "check") {
    try {
      const report = await executeTool("check_service", {});
      process.stdout.write(`${report}\n`);
    } catch (err) {
      process.stderr.write(`error: ${err.message}\n`);
      process.exit(1);
    }
    return;
  }

  if (parsed.command === "speak") {
    try {
      let text = parsed.speakOptions.text;
      if (text === null) {
        text = await readStdinText();
      }
      if (!text || !text.trim()) {
        process.stderr.write("error: provide text to --speak or pipe UTF-8 text on stdin\n");
        process.exit(2);
      }
      const report = await executeTool("speak", {
        text,
        language: parsed.speakOptions.language,
        speed: parsed.speakOptions.speed,
        fast: parsed.speakOptions.fast,
        save_path: parsed.speakOptions.savePath,
      });
      process.stdout.write(`${report}\n`);
    } catch (err) {
      process.stderr.write(`error: ${err.message}\n`);
      process.exit(1);
    }
    return;
  }

  await startStdioServer(executeTool);
}

main().catch((err) => {
  process.stderr.write(`error: ${err?.message || err}\n`);
  process.exit(1);
});
