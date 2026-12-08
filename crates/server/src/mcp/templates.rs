//! The HTML pages of the OAuth flow (agents_mcp/templates). Every value that
//! comes from outside is escaped.

const BASE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>GeoAgents · MCP access</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
         background: #0f172a; color: #e2e8f0; font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { width: 100%; max-width: 420px; background: #1e293b; border: 1px solid #334155;
         border-radius: 14px; padding: 28px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  p { margin: 8px 0; color: #94a3b8; }
  strong { color: #f1f5f9; }
  label { display: block; margin: 14px 0 4px; font-size: 13px; color: #94a3b8; }
  input[type=text], input[type=password] { width: 100%; padding: 9px 12px; border-radius: 8px;
         border: 1px solid #475569; background: #334155; color: #f1f5f9; font: inherit; }
  input:focus { outline: none; border-color: #6366f1; }
  ul { margin: 12px 0; padding-left: 20px; color: #cbd5e1; }
  .row { display: flex; gap: 10px; margin-top: 22px; }
  button { flex: 1; padding: 10px 14px; border: 0; border-radius: 8px; font: inherit; font-weight: 600; cursor: pointer; }
  .primary { background: #4f46e5; color: #fff; }
  .primary:hover { background: #6366f1; }
  .secondary { background: #334155; color: #e2e8f0; }
  .secondary:hover { background: #475569; }
  .link { background: none; color: #818cf8; padding: 0; font-weight: 400; flex: none; text-decoration: underline; }
  .error { margin-top: 14px; padding: 9px 12px; border-radius: 8px; background: #7f1d1d55;
           border: 1px solid #991b1b; color: #fecaca; font-size: 14px; }
  .brand { font-size: 13px; color: #818cf8; font-weight: 600; letter-spacing: .04em; margin-bottom: 14px; }
  .muted { font-size: 13px; }
</style>
</head>
<body><main>
<div class="brand">🌍 GEOAGENTS</div>
<!--content-->
</main></body>
</html>
"#;

/// Escapes a text for HTML content and attribute values (as Django's autoescape).
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

fn page(content: &str) -> String {
    BASE.replace("<!--content-->", content)
}

pub fn error_page(error: &str) -> String {
    page(&format!(
        "<h1>The connection cannot continue</h1>\n<div class=\"error\">{}</div>\n<p class=\"muted\">Start the \
         connection again from your MCP client. If it keeps failing, remove the connector there and add it \
         again.</p>",
        escape(error)
    ))
}

pub struct AuthorizePage<'a> {
    pub client_name: &'a str,
    pub redirect_hostname: &'a str,
    /// The authorization parameters, repeated in every form.
    pub params: &'a [(&'a str, String)],
    pub form_token: &'a str,
    pub login_error: &'a str,
    /// None = the login step; Some = the consent step for that user.
    pub username: Option<&'a str>,
}

fn hidden(name: &str, value: &str) -> String {
    format!("<input type=\"hidden\" name=\"{}\" value=\"{}\">", escape(name), escape(value))
}

pub fn authorize_page(page_data: &AuthorizePage<'_>) -> String {
    let mut hidden_fields = hidden("form_token", page_data.form_token);
    for (name, value) in page_data.params {
        hidden_fields.push_str(&hidden(name, value));
    }
    let client_name = escape(page_data.client_name);

    let content = match page_data.username {
        None => {
            let login_error = if page_data.login_error.is_empty() {
                String::new()
            } else {
                format!("<div class=\"error\">{}</div>", escape(page_data.login_error))
            };
            format!(
                r#"  <h1>Sign in to connect</h1>
  <p><strong>{client_name}</strong> wants to connect to GeoAgents. Sign in with your GeoAgents account.</p>
  <form method="post">
    {hidden_fields}
    <input type="hidden" name="action" value="login">
    <label for="username">Username</label>
    <input id="username" type="text" name="username" autocomplete="username" autofocus required>
    <label for="password">Password</label>
    <input id="password" type="password" name="password" autocomplete="current-password" required>
    {login_error}
    <div class="row"><button class="primary" type="submit">Sign in</button></div>
  </form>"#
            )
        }
        Some(username) => {
            let username = escape(username);
            let redirect_hostname = escape(page_data.redirect_hostname);
            format!(
                r#"  <h1>Allow access?</h1>
  <p><strong>{client_name}</strong> is asking to use GeoAgents as <strong>{username}</strong>. It will be able to:</p>
  <ul>
    <li>see the agents you have access to and their GIS layers</li>
    <li>ask them questions and run their spatial tools (read-only)</li>
    <li>read the results of the runs it launches</li>
  </ul>
  <p class="muted">After you decide, you will be sent back to <strong>{redirect_hostname}</strong>. Allow it only if you started this connection yourself.</p>
  <form method="post">
    {hidden_fields}
    <input type="hidden" name="action" value="decide">
    <div class="row">
      <button class="secondary" type="submit" name="decision" value="deny">Deny</button>
      <button class="primary" type="submit" name="decision" value="allow">Allow</button>
    </div>
  </form>
  <form method="post" style="margin-top:16px">
    {hidden_fields}
    <input type="hidden" name="action" value="logout">
    <span class="muted">Not {username}? </span><button class="link" type="submit">Use another account</button>
  </form>"#
            )
        }
    };
    page(&content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolated_values_are_escaped() {
        let params = [("state", "\"><script>alert(1)</script>".to_string())];
        let html = authorize_page(&AuthorizePage {
            client_name: "<b>Evil</b>",
            redirect_hostname: "claude.ai",
            params: &params,
            form_token: "t&1",
            login_error: "<i>no</i>",
            username: None,
        });
        assert!(html.contains("Sign in to connect"));
        assert!(html.contains("&lt;b&gt;Evil&lt;/b&gt;"));
        assert!(html.contains("value=\"&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;\""));
        assert!(html.contains("&lt;i&gt;no&lt;/i&gt;"));
        assert!(html.contains("value=\"t&amp;1\""));
        assert!(!html.contains("<script>"));

        let consent = authorize_page(&AuthorizePage {
            client_name: "Claude",
            redirect_hostname: "claude.ai",
            params: &params,
            form_token: "t",
            login_error: "",
            username: Some("ana<"),
        });
        assert!(consent.contains("Allow access?"));
        assert!(consent.contains("<strong>ana&lt;</strong>"));
        assert!(consent.contains("<strong>claude.ai</strong>"));
        assert!(error_page("a<b").contains("a&lt;b"));
    }
}
