#!/usr/bin/env node

import { formatHelp, PACKAGE_NAME, PACKAGE_VERSION, parseCliArgs } from "../src/config.mjs";
import { createTtsClient } from "../src/http.mjs";
import { startStdioServer } from "../src/server.mjs";
import { createToolExecutor } from "../src/tools.mjs";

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

  await startStdioServer(executeTool);
}

main().catch((err) => {
  process.stderr.write(`error: ${err?.message || err}\n`);
  process.exit(1);
});
