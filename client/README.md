# HTTP Command-Line Client

`gpt-sovits-client` sends text to a running GPT-SoVITS service and saves its WAV
response. Use it from a shell, a script, or an agent's command provider.
The service owns models, reference audio, SV embeddings, and inference settings.

The client is included in Linux, macOS, and Windows CPU binary archives and builds independently.
Hermes connects directly using its built-in OpenAI provider;
see [Hermes configuration](../agents/VOICE_API_PLAYBOOK.md#3-hermes-configuration). This client is
optional for shell scripts and command providers.

## Install

Use `gpt-sovits-client` from the [binary archive](https://github.com/ricardomlee/gpt-sovits-rs/releases),
or install from the repository root with stable Rust and Cargo:

```bash
cargo install --locked --path client
gpt-sovits-client --help
```

Cargo installs into `$CARGO_HOME/bin` (normally `~/.cargo/bin`); add it to `PATH`.
This standalone crate builds independently of the inference engine, libsoxr, and CUDA.

## Use

Choose a configured voice from `GET /voices`:

```bash
curl --fail-with-body http://127.0.0.1:9880/voices
gpt-sovits-client --voice demo --text 'Hello, how can I help?' -o reply.wav
printf '%s\n' 'Hello, how can I help?' | gpt-sovits-client --voice demo > reply.wav
```

`--voice` is required. `--url` defaults to `http://127.0.0.1:9880`; supply the service
base URL, including any reverse-proxy prefix. `--text` defaults to UTF-8 stdin,
and omitting `-o` / `--output` sends WAV bytes to stdout. `--timeout` defaults to
120 seconds for the HTTP request, including queueing and audio download. If the
server enables `GPT_SOVITS_API_KEY`, export the same `GPT_SOVITS_API_KEY`
environment variable and the client sends `Authorization: Bearer <key>`
automatically.

By default each `/tts` request contains only `voice` and `text`. Add `--fast` to send
`"fast": true` for that request. On a compatible service this reduces sampling steps
for v3, v4 and v5 Dev. On v5 Turbo it reuses reference attention across requests
for the same voice. Timbre may change. The speaking rate stays the same.
Language, splitting and GPT sampling follow the server settings. The client
waits for the complete mono PCM16 WAV at the voice’s native rate (24, 32 or 48 kHz). It reports failures on stderr with a
nonzero exit code and does not retry automatically or follow redirects.

With `-o`, a temporary file is validated before replacing the destination; failed
requests preserve an existing file. Shell redirection (`> reply.wav`) truncates
the destination before the client starts, so use `-o` when replacing a recording.

Agent configuration and sentence-by-sentence playback: [Voice API Playbook](../agents/VOICE_API_PLAYBOOK.md).
Build and test commands: [Development](../docs/DEVELOPMENT.md#http-client).
