//! Model-free documentation, CLI sync, version parity, and repository hygiene checks.
//! Bash is parsed, never executed; no network requests.
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn documents() -> Vec<PathBuf> {
    fn collect(directory: &Path, paths: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect(&path, paths);
            } else if path.extension().is_some_and(|extension| extension == "md") {
                paths.push(path);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = [
        "README.md",
        "README.zh-CN.md",
        "AGENTS.md",
        "THIRD_PARTY.md",
        "mcp/README.md",
        "mcp/skills/gpt-sovits-tts/SKILL.md",
        "site/README.md",
        "examples/samples/README.md",
        "experiments/cuda-oxide/README.md",
        "experiments/wasm-sovits/README.md",
    ]
    .into_iter()
    .map(|path| root.join(path))
    .collect::<Vec<_>>();
    collect(&root.join("docs"), &mut paths);
    collect(&root.join("agents"), &mut paths);
    paths.sort();
    paths
}

fn blocks(markdown: &str) -> Vec<(String, String)> {
    let mut result = Vec::new();
    let mut current = None;
    for event in Parser::new_ext(markdown, Options::ENABLE_TABLES) {
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(language))) => {
                current = Some((language.into_string(), String::new()));
            }
            Event::Text(text) => {
                if let Some((_, code)) = &mut current {
                    code.push_str(&text);
                }
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some(block) = current.take() {
                    result.push(block);
                }
            }
            _ => {}
        }
    }
    result
}

fn github_slug(heading: &str) -> String {
    let mut slug = String::new();
    for ch in heading.trim().chars() {
        if ch == ' ' {
            slug.push('-');
        } else if ch == '-' || ch == '_' || ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                slug.push(lower);
            }
        }
    }
    slug
}

fn extract_html_attr(html: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let rest = html.split_once(&needle)?.1;
    let value = rest.split_once('"')?.0;
    (!value.is_empty()).then(|| value.to_string())
}

fn markdown_anchors(markdown: &str) -> HashSet<String> {
    let mut anchors = HashSet::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut in_heading = false;
    let mut heading_text = String::new();

    for event in Parser::new_ext(markdown, Options::ENABLE_TABLES) {
        match event {
            Event::Start(Tag::Heading { .. }) => {
                in_heading = true;
                heading_text.clear();
            }
            Event::Text(text) | Event::Code(text) if in_heading => {
                heading_text.push_str(&text);
            }
            Event::End(TagEnd::Heading(_)) => {
                in_heading = false;
                let base = github_slug(&heading_text);
                if !base.is_empty() {
                    let seen = counts.entry(base.clone()).or_insert(0);
                    let slug = if *seen == 0 {
                        base
                    } else {
                        format!("{base}-{seen}")
                    };
                    *seen += 1;
                    anchors.insert(slug);
                }
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                if let Some(name) = extract_html_attr(&html, "name") {
                    anchors.insert(name);
                }
                if let Some(id) = extract_html_attr(&html, "id") {
                    anchors.insert(id);
                }
            }
            _ => {}
        }
    }
    anchors
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            out.push(byte);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[test]
fn local_markdown_links_and_anchors_exist() {
    let mut anchor_cache: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    let mut failures = Vec::new();

    for path in documents() {
        let markdown = fs::read_to_string(&path).unwrap();
        for event in Parser::new_ext(&markdown, Options::ENABLE_TABLES) {
            let destination = match event {
                Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) => dest_url,
                _ => continue,
            };
            if destination.contains(':') || destination.starts_with("//") {
                continue;
            }
            let (before_hash, fragment) = match destination.split_once('#') {
                Some((left, right)) => (left, Some(right)),
                None => (destination.as_ref(), None),
            };
            let target = before_hash.split('?').next().unwrap();
            let resolved = if target.is_empty() {
                path.clone()
            } else {
                let candidate = path.parent().unwrap().join(target);
                if !candidate.exists() {
                    failures.push(format!(
                        "{}: broken local link {destination}",
                        path.display()
                    ));
                    continue;
                }
                candidate
            };
            if let Some(fragment) = fragment
                && !fragment.is_empty()
                && resolved.extension().is_some_and(|ext| ext == "md")
            {
                let canonical = fs::canonicalize(&resolved).unwrap();
                let anchors = anchor_cache
                    .entry(canonical)
                    .or_insert_with(|| markdown_anchors(&fs::read_to_string(&resolved).unwrap()));
                let decoded = percent_decode(fragment);
                if !anchors.contains(&decoded) {
                    failures.push(format!(
                        "{}: broken markdown anchor #{decoded} in {destination}",
                        path.display()
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Broken markdown links/anchors:\n{}",
        failures.join("\n")
    );
}

#[test]
fn json_examples_parse() {
    for path in documents() {
        for (language, code) in blocks(&fs::read_to_string(&path).unwrap()) {
            let values = match language.as_str() {
                "json" => vec![code.as_str()],
                "jsonl" => code
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .collect(),
                _ => continue,
            };
            for value in values {
                serde_json::from_str::<serde_json::Value>(value).unwrap_or_else(|error| {
                    panic!("{}: invalid {language}: {error}", path.display())
                });
            }
        }
    }
}

#[test]
fn archived_release_notes_pin_links_to_their_own_tags() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repository = "https://github.com/ricardomlee/gpt-sovits-rs";
    let mut checked = 0;
    for entry in fs::read_dir(root.join("docs/releases")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "md") {
            continue;
        }
        let tag = path.file_stem().unwrap().to_str().unwrap();
        let notes = fs::read_to_string(&path).unwrap();
        assert!(!notes.trim().is_empty(), "empty release notes for {tag}");
        for event in Parser::new_ext(&notes, Options::ENABLE_TABLES) {
            let destination = match event {
                Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) => dest_url,
                _ => continue,
            };
            assert!(
                destination.starts_with("https://"),
                "{tag} requires absolute HTTPS links: {destination}"
            );
            // Historical paths belong to the tagged tree and may no longer exist on master.
            if let Some(target) = destination.strip_prefix(&format!("{repository}/blob/")) {
                assert!(
                    target.starts_with(&format!("{tag}/")),
                    "release documentation link must pin {tag}: {destination}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "expected archived release documentation links");
}

#[test]
fn generated_release_links_target_existing_guides() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = fs::read_to_string(root.join(".github/workflows/release.yml")).unwrap();
    for guide in ["docs/README.md", "docs/WINDOWS.md", "docs/MODELS.md"] {
        assert!(root.join(guide).is_file(), "missing guide {guide}");
        assert!(workflow.contains(&format!("/blob/${{{{ github.ref_name }}}}/{guide}")));
    }
}

#[cfg(unix)]
#[test]
fn bash_examples_are_syntax_checked_not_executed() {
    use std::{io::Write, process::Stdio};
    for path in documents() {
        for (language, code) in blocks(&fs::read_to_string(&path).unwrap()) {
            if !matches!(language.as_str(), "bash" | "sh") {
                continue;
            }
            let mut child = Command::new("bash")
                .arg("-n")
                .env_remove("BASH_ENV")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("bash is required to check shell examples");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(code.as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "{}: invalid shell syntax: {}",
                path.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn documented_cli_options_match_binary_help_bidirectionally() {
    let help = Command::new(env!("CARGO_BIN_EXE_gpt-sovits"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    let help = String::from_utf8(help.stdout).unwrap();

    let mut binary_flags = BTreeSet::new();
    let mut in_options = false;
    for line in help.lines() {
        if line == "Options:" {
            in_options = true;
            continue;
        }
        if !in_options {
            continue;
        }
        for token in line.split_whitespace() {
            let cleaned = token.trim_end_matches(',');
            if cleaned.starts_with("--")
                && cleaned.len() > 2
                && cleaned
                    .chars()
                    .skip(2)
                    .all(|c| c.is_ascii_lowercase() || c == '-')
                && !matches!(cleaned, "--help" | "--version")
            {
                binary_flags.insert(cleaned.to_string());
                break;
            }
        }
    }
    assert!(binary_flags.len() >= 20, "failed to parse --help options");

    let markdown = include_str!("../docs/API.md");
    let section = markdown
        .split("## CLI\n")
        .nth(1)
        .unwrap()
        .split("## Rust API\n")
        .next()
        .unwrap();
    let mut documented_flags = BTreeSet::new();
    for event in Parser::new_ext(section, Options::ENABLE_TABLES) {
        if let Event::Code(code) = event
            && code.starts_with("--")
        {
            let flag = code.split_whitespace().next().unwrap();
            documented_flags.insert(flag.to_string());
        }
    }

    let unsupported: Vec<_> = documented_flags.difference(&binary_flags).collect();
    assert!(
        unsupported.is_empty(),
        "docs/API.md documents unsupported CLI flags: {unsupported:?}"
    );
    let undocumented: Vec<_> = binary_flags.difference(&documented_flags).collect();
    assert!(
        undocumented.is_empty(),
        "gpt-sovits --help exposes flags missing from docs/API.md ## CLI: {undocumented:?}"
    );
}

#[test]
fn model_guide_lists_the_available_public_demos() {
    let output = Command::new(env!("CARGO_BIN_EXE_gpt-sovits-convert"))
        .args(["prepare-demo", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    let guide = include_str!("../docs/MODELS.md")
        .split_once("## 一键准备指定模型\n")
        .unwrap()
        .1
        .split("\n## ")
        .next()
        .unwrap();
    let models = help
        .split_once("[possible values: ")
        .unwrap()
        .1
        .split_once(']')
        .unwrap()
        .0;
    for name in models.split(',').map(str::trim) {
        assert!(guide.contains(&format!("`{name}`")), "Missing demo {name}");
    }
}

#[test]
fn workspace_versions_and_lockfiles_match() {
    let expected = env!("CARGO_PKG_VERSION");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    let check_manifest = |relative: &str, name: &str| {
        let value: toml::Value =
            toml::from_str(&fs::read_to_string(root.join(relative)).unwrap()).unwrap();
        assert_eq!(value["package"]["name"].as_str(), Some(name), "{relative}");
        assert_eq!(
            value["package"]["version"].as_str(),
            Some(expected),
            "{relative} version out of sync with Cargo.toml ({expected})"
        );
    };
    let check_lockfile = |relative: &str, name: &str| {
        let value: toml::Value =
            toml::from_str(&fs::read_to_string(root.join(relative)).unwrap()).unwrap();
        let pkg = value["package"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("{relative} missing package {name}"));
        assert_eq!(
            pkg["version"].as_str(),
            Some(expected),
            "{relative} lockfile version for {name} out of sync with Cargo.toml ({expected})"
        );
    };

    check_manifest("Cargo.toml", "gpt-sovits-rs");
    check_lockfile("Cargo.lock", "gpt-sovits-rs");
    check_lockfile("experiments/wasm-sovits/Cargo.lock", "gpt-sovits-rs");

    let mcp_pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("mcp/package.json")).unwrap()).unwrap();
    assert_eq!(mcp_pkg["name"].as_str(), Some("gpt-sovits-mcp"));
    assert_eq!(
        mcp_pkg["version"].as_str(),
        Some(expected),
        "mcp/package.json version out of sync with Cargo.toml ({expected})"
    );

    let plugin_manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root.join("mcp/.claude-plugin/plugin.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plugin_manifest["name"].as_str(), Some("gpt-sovits"));
    assert_eq!(
        plugin_manifest["version"].as_str(),
        Some(expected),
        "mcp/.claude-plugin/plugin.json version out of sync with Cargo.toml ({expected})"
    );

    let marketplace: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root.join(".claude-plugin/marketplace.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        marketplace["plugins"][0]["name"].as_str(),
        Some("gpt-sovits")
    );
    assert_eq!(marketplace["plugins"][0]["source"].as_str(), Some("./mcp"));
    assert_eq!(
        marketplace["plugins"][0]["version"].as_str(),
        Some(expected),
        ".claude-plugin/marketplace.json version out of sync with Cargo.toml ({expected})"
    );

    let mcp_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("mcp/.mcp.json")).unwrap()).unwrap();
    assert_eq!(
        mcp_json["mcpServers"]["gpt-sovits"]["command"].as_str(),
        Some("node")
    );
}

#[test]
fn tracked_files_respect_privacy_and_packaging_contracts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        root.join("THIRD_PARTY.md").is_file(),
        "THIRD_PARTY.md must remain at repository root for Docker and archive packaging"
    );
    let windows_doc = fs::read_to_string(root.join("docs/WINDOWS.md")).unwrap();
    assert!(
        !windows_doc.contains("## Package verification"),
        "docs/WINDOWS.md is shipped verbatim to Windows end users; keep CI steps in agents/RELEASE_RUNBOOK.md"
    );

    if !root.join(".git").exists() {
        return;
    }
    let output = Command::new("git")
        .args(["ls-files"])
        .current_dir(root)
        .output()
        .expect("git ls-files");
    assert!(output.status.success());

    let forbidden_extensions = [
        ".safetensors",
        ".ckpt",
        ".pth",
        ".pt",
        ".bin",
        ".npy",
        ".npz",
    ];
    let audio_extensions = [".wav", ".mp3", ".ogg"];

    for file in String::from_utf8(output.stdout).unwrap().lines() {
        assert!(
            file != ".env" && !file.ends_with("/.env"),
            "private .env file must never be tracked: {file}"
        );
        for prefix in ["voices/", "models/", "outputs/", "debug_py/", "debug_rs/"] {
            assert!(
                !file.starts_with(prefix),
                "private runtime/debug directory must never be tracked: {file}"
            );
        }
        for ext in forbidden_extensions {
            assert!(
                !file.ends_with(ext),
                "binary model/debug artifact must never be tracked: {file}"
            );
        }
        for ext in audio_extensions {
            if file.ends_with(ext) {
                assert!(
                    file.starts_with("examples/samples/"),
                    "audio file outside reviewed examples/samples/ allowlist must not be tracked: {file}"
                );
            }
        }
    }
}

#[test]
fn fenced_block_parser_handles_json_lines_and_ignores_inline_examples() {
    let parsed = blocks("`inline`\n\n```jsonl\n{\"a\":1}\n{\"a\":2}\n```\n");
    assert_eq!(parsed, [("jsonl".into(), "{\"a\":1}\n{\"a\":2}\n".into())]);
}
