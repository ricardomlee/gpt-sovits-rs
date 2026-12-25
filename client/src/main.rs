use std::io::{self, IsTerminal, Read, Seek};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use tempfile::NamedTempFile;
use url::Url;

#[derive(Debug, Parser)]
#[command(
    version,
    about = "Synthesize speech through a running GPT-SoVITS HTTP service"
)]
struct Args {
    /// Service base URL (without /tts or /v1)
    #[arg(long, default_value = "http://127.0.0.1:9880", value_parser = parse_url)]
    url: Url,

    /// Voice name from GET /voices; inference settings come from the server
    #[arg(long)]
    voice: String,

    /// Text to synthesize; reads UTF-8 from stdin when omitted
    #[arg(long)]
    text: Option<String>,

    /// Request faster v3, v4 or v5 Dev sampling (may change timbre)
    #[arg(long)]
    fast: bool,

    /// Output WAV file; writes WAV bytes to stdout when omitted
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// HTTP timeout in seconds, including queueing and audio download
    #[arg(long, default_value_t = 120, value_parser = clap::value_parser!(u64).range(1..))]
    timeout: u64,
}

fn parse_url(value: &str) -> Result<Url, String> {
    let url = Url::parse(value).map_err(|e| e.to_string())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("expected an http:// or https:// service URL".into());
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err("service URL must not contain a query or fragment".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("service URL must not contain credentials".into());
    }
    Ok(url)
}

fn main() {
    if let Err(error) = run(Args::parse()) {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

const API_KEY_ENV: &str = "GPT_SOVITS_API_KEY";

fn read_optional_api_key() -> Result<Option<String>> {
    let Some(raw) = std::env::var_os(API_KEY_ENV) else {
        return Ok(None);
    };
    let value = raw
        .into_string()
        .map_err(|_| anyhow::anyhow!("{API_KEY_ENV} must be valid UTF-8"))?;
    if value.is_empty() {
        return Ok(None);
    }
    ensure!(
        value.trim() == value && !value.bytes().any(|b| b.is_ascii_control()),
        "{API_KEY_ENV} must not contain leading/trailing whitespace or control characters"
    );
    Ok(Some(value))
}

fn run(args: Args) -> Result<()> {
    ensure!(!args.voice.trim().is_empty(), "--voice must not be empty");
    let api_key = read_optional_api_key()?;
    let text = match args.text {
        Some(text) => text,
        None => {
            ensure!(
                !io::stdin().is_terminal(),
                "provide --text or pipe UTF-8 text to stdin"
            );
            let mut text = String::new();
            io::stdin()
                .read_to_string(&mut text)
                .context("read UTF-8 text from stdin")?;
            text
        }
    };
    ensure!(!text.trim().is_empty(), "text must not be empty");
    ensure!(
        args.output.is_some() || !io::stdout().is_terminal(),
        "provide --output or redirect WAV output to a file or pipe"
    );

    let endpoint = format!("{}/tts", args.url.as_str().trim_end_matches('/'));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(args.timeout)))
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent.post(&endpoint).header("Accept", "audio/wav");
    if let Some(key) = api_key.as_deref() {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut body = serde_json::json!({"voice": args.voice, "text": text.trim()});
    if args.fast {
        body["fast"] = true.into();
    }
    let mut response = request.send_json(body).context("TTS request failed")?;
    let status = response.status().as_u16();
    if status >= 400 {
        let mut detail = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(8192)
            .read_to_end(&mut detail)
            .ok();
        bail!(
            "TTS returned HTTP {status}: {}",
            String::from_utf8_lossy(&detail).trim()
        );
    }
    ensure!(status == 200, "TTS returned HTTP {status}");
    let mime = response
        .headers()
        .get("Content-Type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim();
    ensure!(
        mime.eq_ignore_ascii_case("audio/wav") || mime.eq_ignore_ascii_case("audio/x-wav"),
        "expected audio/wav, received Content-Type: {mime:?}"
    );

    // Keep incomplete downloads separate from the destination, even when replacing a file.
    let mut wav = match args.output.as_ref() {
        Some(path) => NamedTempFile::new_in(
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        ),
        None => NamedTempFile::new(),
    }
    .context("create temporary WAV file")?;
    io::copy(&mut response.body_mut().as_reader(), &mut wav).context("download WAV")?;
    wav.rewind()?;
    validate_wav(&mut wav)?;

    match args.output {
        Some(path) => {
            wav.persist(&path)
                .with_context(|| format!("save WAV to {}", path.display()))?;
        }
        None => {
            wav.rewind()?;
            io::copy(&mut wav, &mut io::stdout().lock()).context("write WAV to stdout")?;
        }
    }
    Ok(())
}

fn validate_wav(wav: &mut NamedTempFile) -> Result<()> {
    let mut reader =
        hound::WavReader::new(io::BufReader::new(wav)).context("invalid WAV response")?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && matches!(spec.sample_rate, 24_000 | 32_000 | 48_000)
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected 24, 32 or 48 kHz mono PCM16 WAV"
    );
    ensure!(reader.duration() > 0, "empty WAV response");
    for sample in reader.samples::<i16>() {
        sample.context("incomplete WAV response")?;
    }
    Ok(())
}
