//! `geoagents mcp-tunnel`: publishes the MCP server of an installation with
//! no way in from the internet through a Cloudflare tunnel, to connect it to
//! Claude, ChatGPT or another remote MCP client. Port of the `mcp_tunnel`
//! management command.
//!
//! Without `--token` or `--config` it opens a quick tunnel
//! (`*.trycloudflare.com`): no Cloudflare account needed, but the URL changes
//! on every start. With a named tunnel the URL is fixed.
//!
//! Only the MCP server is served through the tunnel URL (see `http::guard`).

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, bail};
use clap::Args;
use geoagents_common::Settings;
use once_cell::sync::Lazy;
use regex::Regex;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use super::shutdown_signal;

static URL_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"https://[a-z0-9-]+\.trycloudflare\.com").expect("valid regex"));
const PROBE_HOST: &str = "geoagents-check.trycloudflare.com";
const METADATA_PATH: &str = "/.well-known/oauth-protected-resource/mcp";

#[derive(Args)]
pub struct TunnelArgs {
    /// Local port of the server
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Local host of the server
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Start the server too, already prepared for the tunnel
    #[arg(long)]
    pub serve: bool,
    /// Token of a named tunnel (fixed URL)
    #[arg(long, env = "CLOUDFLARE_TUNNEL_TOKEN", hide_env_values = true, default_value = "")]
    pub token: String,
    /// cloudflared configuration file of a named tunnel (fixed URL)
    #[arg(long, default_value = "")]
    pub config: String,
    /// With --token or --config: the public domain of the tunnel, to show the URL
    #[arg(long, default_value = "")]
    pub hostname: String,
}

/// `(status, body)` of a GET; status 0 when there is no connection.
async fn get(url: &str, host: &str, timeout_s: u64) -> (u16, String) {
    let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(timeout_s)).build() else {
        return (0, String::new());
    };
    let mut request = client.get(url).header("user-agent", "geoagents-mcp-tunnel");
    if !host.is_empty() {
        request = request.header("host", host).header("x-forwarded-proto", "https");
    }
    match request.send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            (status, response.text().await.unwrap_or_default())
        }
        Err(_) => (0, String::new()),
    }
}

fn find_in_path(program: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths).map(|dir| dir.join(program)).find(|path| path.is_file())
}

fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

async fn start_server(host: &str, port: u16) -> anyhow::Result<Child> {
    println!("Starting the server on {host}:{port}...");
    let mut server = Command::new(std::env::current_exe()?)
        .args(["serve", "--host", host, "--port", &port.to_string()])
        .env("AGENTS_MCP_TUNNEL", "true")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    for _ in 0..40 {
        if server.try_wait()?.is_some() {
            bail!("The server did not start (is port {port} in use?).");
        }
        if get(&format!("http://{host}:{port}/mcp/health"), "", 5).await.0 == 200 {
            return Ok(server);
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!("The server does not answer.")
}

async fn check_local_server(local: &str, named: bool) -> anyhow::Result<()> {
    match get(&format!("{local}/mcp/health"), "", 5).await.0 {
        0 => bail!("There is no server on {local}. Start it, give its port with --port, or use --serve."),
        200 => {}
        status => bail!("{local}/mcp/health answers {status}: is it GeoAgents with the MCP enabled?"),
    }
    if named {
        return Ok(());
    }
    // The server must accept the host of the tunnel: one is tried.
    if get(&format!("{local}{METADATA_PATH}"), PROBE_HOST, 5).await.0 != 200 {
        bail!(
            "The server rejects the requests that arrive through the tunnel. Start it with \
             AGENTS_MCP_TUNNEL=true (in .env or the environment), or use --serve so that this command does it."
        );
    }
    Ok(())
}

fn announce(base: &str, quick: bool) {
    let url = format!("{base}/mcp");
    println!();
    println!("  MCP server published");
    println!("  MCP URL:  {url}");
    println!();
    println!("  Claude (web or desktop): Settings → Connectors → Add custom connector → paste the URL.");
    println!("  Claude Code:             claude mcp add --transport http geoagents {url}");
    println!("  On connecting the browser opens: log in with your GeoAgents user and press «Allow».");
    println!();
    if quick {
        println!("  Quick tunnel: the URL changes every time it is opened. For a fixed URL, create a named");
        println!("  tunnel in Cloudflare and pass its token with --token.");
    }
    println!("  Only the MCP is served through this URL. Ctrl+C closes the tunnel.");
    println!();
}

async fn verify_public(base: &str) {
    // The DNS of the tunnel takes a few seconds to propagate.
    for _ in 0..10 {
        let (status, body) = get(&format!("{base}{METADATA_PATH}"), "", 8).await;
        if status == 200 && body.contains(&format!("{base}/mcp")) {
            println!("  Checked: the MCP answers through the public URL.\n");
            return;
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
    println!("  The public URL could not be checked from this machine (it may take a while to be");
    println!("  available, or this network does not resolve trycloudflare.com). Try to connect.\n");
}

async fn run_quick_tunnel(cloudflared: &PathBuf, local: &str) -> anyhow::Result<()> {
    println!("Opening a Cloudflare tunnel to {local}...");
    let mut tunnel = Command::new(cloudflared)
        .args(["tunnel", "--no-autoupdate", "--url", local])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    // cloudflared writes its log, with the URL, to stderr.
    let stderr = tunnel.stderr.take().ok_or_else(|| anyhow!("cloudflared has no output"))?;
    let mut lines = BufReader::new(stderr).lines();
    let mut log: Vec<String> = Vec::new();

    let find_url = async {
        while let Ok(Some(line)) = lines.next_line().await {
            let found = URL_RE.find(&line).map(|found| found.as_str().to_string());
            log.push(line);
            if log.len() > 40 {
                log.remove(0);
            }
            if found.is_some() {
                return found;
            }
        }
        None
    };
    let url = tokio::time::timeout(Duration::from_secs(45), find_url).await.ok().flatten();
    let tail = |log: &[String], n: usize| log[log.len().saturating_sub(n)..].join("\n");
    let Some(url) = url else {
        bail!("cloudflared gave no public URL:\n{}", tail(&log, 15));
    };

    announce(&url, true);
    verify_public(&url).await;
    // Keep draining the log so that cloudflared never blocks on a full pipe.
    while let Ok(Some(line)) = lines.next_line().await {
        log.push(line);
        if log.len() > 40 {
            log.remove(0);
        }
    }
    let _ = tunnel.wait().await;
    bail!("cloudflared closed:\n{}", tail(&log, 10))
}

async fn run_named_tunnel(
    settings: &Settings,
    cloudflared: &PathBuf,
    token: &str,
    config: &str,
    hostname: &str,
) -> anyhow::Result<()> {
    println!("Opening the named tunnel...");
    let mut command = Command::new(cloudflared);
    if config.is_empty() {
        // The token goes in the environment: on the command line any user of
        // the machine would see it with `ps`.
        command.args(["tunnel", "--no-autoupdate", "run"]).env("TUNNEL_TOKEN", token);
    } else {
        command.args(["tunnel", "--no-autoupdate", "--config"]).arg(expand_home(config)).arg("run");
    }
    let mut tunnel = command.kill_on_drop(true).spawn()?;
    let mut base = settings.public_base_url.trim().to_string();
    if !hostname.is_empty() {
        base = format!("https://{}", hostname.trim_start_matches("https://").trim_end_matches('/'));
    }
    if base.is_empty() {
        println!(
            "Tunnel running. The MCP URL is https://<your tunnel domain>/mcp \
             (set AGENTS_PUBLIC_BASE_URL or --hostname to see it here)."
        );
    } else {
        announce(&base, false);
    }
    tunnel.wait().await?;
    Ok(())
}

pub async fn run(settings: &Settings, args: TunnelArgs) -> anyhow::Result<()> {
    if !settings.mcp_enabled {
        bail!("The MCP server is disabled (AGENTS_MCP_ENABLED=false).");
    }
    let Some(cloudflared) = find_in_path("cloudflared") else {
        bail!(
            "cloudflared is not installed. Install it from \
             https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
        );
    };
    let local = format!("http://{}:{}", args.host, args.port);
    let named = !args.token.is_empty() || !args.config.is_empty();
    if !args.config.is_empty() && !expand_home(&args.config).is_file() {
        bail!("The configuration file does not exist: {}", args.config);
    }

    // The children are killed when this function returns (kill_on_drop).
    let _server = if args.serve { Some(start_server(&args.host, args.port).await?) } else { None };
    let tunnel = async {
        check_local_server(&local, named).await?;
        if named {
            run_named_tunnel(settings, &cloudflared, &args.token, &args.config, &args.hostname).await
        } else {
            run_quick_tunnel(&cloudflared, &local).await
        }
    };
    tokio::select! {
        result = tunnel => result,
        _ = shutdown_signal() => {
            println!("\nTunnel closed.");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_tunnel_url_is_found_in_the_log() {
        let line = "2026-12-07T10:00:00Z INF |  https://calm-river-12ab.trycloudflare.com   |";
        assert_eq!(URL_RE.find(line).map(|m| m.as_str()), Some("https://calm-river-12ab.trycloudflare.com"));
        assert!(URL_RE.find("https://example.com").is_none());
    }
}
