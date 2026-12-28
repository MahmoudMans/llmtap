use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{LlmtapError, Result};

/// Single benchmark case loaded from a JSONL prompt suite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPrompt {
    pub id: String,
    #[serde(default)]
    pub messages: Option<Vec<Value>>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub expect_json: bool,
    #[serde(default)]
    pub expect_tool: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

impl BenchPrompt {
    /// Returns a human-readable prompt summary for reports.
    pub fn display_prompt(&self) -> String {
        if let Some(ref p) = self.prompt {
            return p.clone();
        }
        if let Some(ref messages) = self.messages {
            if let Some(user_content) = messages.iter().rev().find_map(|m| {
                if m.get("role").and_then(Value::as_str) == Some("user") {
                    m.get("content").and_then(Value::as_str)
                } else {
                    None
                }
            }) {
                return user_content.to_string();
            }
            return messages
                .iter()
                .filter_map(|m| m.get("content").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(" ");
        }
        String::new()
    }

    /// Synthesizes OpenAI `messages` array from either `messages` or legacy `prompt`.
    pub fn build_chat_messages(&self) -> Vec<Value> {
        if let Some(ref messages) = self.messages {
            return messages.clone();
        }
        let content = self.prompt.as_deref().unwrap_or("");
        vec![json!({
            "role": "user",
            "content": content
        })]
    }
}

/// Parsed `--target <name=base_url,model>` benchmark specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchTarget {
    pub name: String,
    pub base_url: String,
    pub model: String,
}

/// Parses a JSONL string into validated [`BenchPrompt`] entries.
pub fn parse_prompts_jsonl(raw: &str) -> Result<Vec<BenchPrompt>> {
    let mut prompts = Vec::new();
    let mut seen_ids = HashSet::new();

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let prompt: BenchPrompt = serde_json::from_str(trimmed).map_err(|err| {
            LlmtapError::BadRequest(format!("invalid JSONL on line {line_no}: {err}"))
        })?;

        if prompt.id.trim().is_empty() {
            return Err(LlmtapError::BadRequest(format!(
                "prompt on line {line_no} has an empty 'id'"
            )));
        }
        if !seen_ids.insert(prompt.id.clone()) {
            return Err(LlmtapError::BadRequest(format!(
                "duplicate prompt id '{}' on line {line_no}",
                prompt.id
            )));
        }

        let has_messages = prompt.messages.as_ref().is_some_and(|m| !m.is_empty());
        let has_prompt = prompt.prompt.as_ref().is_some_and(|p| !p.trim().is_empty());
        if !has_messages && !has_prompt {
            return Err(LlmtapError::BadRequest(format!(
                "prompt '{}' (line {line_no}) must define non-empty 'messages' or 'prompt'",
                prompt.id
            )));
        }

        prompts.push(prompt);
    }

    if prompts.is_empty() {
        return Err(LlmtapError::BadRequest(
            "prompts JSONL suite is empty".to_string(),
        ));
    }

    Ok(prompts)
}

/// Loads and validates a JSONL prompt suite from disk.
pub fn load_prompts_jsonl(path: &Path) -> Result<Vec<BenchPrompt>> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        LlmtapError::BadRequest(format!(
            "failed to read prompts file '{}': {err}",
            path.display()
        ))
    })?;
    parse_prompts_jsonl(&raw)
}

/// Parses a single `--target <name=base_url,model>` specification.
pub fn parse_target_spec(spec: &str) -> Result<BenchTarget> {
    let expected = "expected format: name=base_url,model";
    let (name_raw, rest) = spec.split_once('=').ok_or_else(|| {
        LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (missing '='; {expected})"
        ))
    })?;
    let (url_raw, model_raw) = rest.split_once(',').ok_or_else(|| {
        LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (missing ','; {expected})"
        ))
    })?;

    let name = name_raw.trim();
    let base_url = url_raw.trim();
    let model = model_raw.trim();

    if name.is_empty() {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (empty target name; {expected})"
        )));
    }
    let host_part = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"));
    if !host_part.is_some_and(|h| !h.trim().is_empty()) {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (base_url '{base_url}' must start with http:// or https:// with a host; {expected})"
        )));
    }
    if model.is_empty() {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (empty model name; {expected})"
        )));
    }

    Ok(BenchTarget {
        name: name.to_string(),
        base_url: base_url.trim_end_matches('/').to_string(),
        model: model.to_string(),
    })
}

/// Parses all `--target` arguments, requiring at least 2 distinct targets.
pub fn parse_targets(specs: &[String]) -> Result<Vec<BenchTarget>> {
    if specs.len() < 2 {
        return Err(LlmtapError::BadRequest(format!(
            "benchmark requires at least 2 --target specs (got {})",
            specs.len()
        )));
    }

    let mut targets = Vec::with_capacity(specs.len());
    let mut seen_names = HashSet::new();
    for spec in specs {
        let target = parse_target_spec(spec)?;
        if !seen_names.insert(target.name.clone()) {
            return Err(LlmtapError::BadRequest(format!(
                "duplicate --target name '{}'",
                target.name
            )));
        }
        targets.push(target);
    }

    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_prompts_jsonl_verbatim() {
        let raw = include_str!("../examples/prompts.jsonl");
        let prompts = parse_prompts_jsonl(raw).expect("example prompts parse");
        assert_eq!(prompts.len(), 6);
        assert_eq!(prompts.iter().filter(|p| p.expect_json).count(), 2);
        assert_eq!(
            prompts.iter().filter(|p| p.expect_tool.is_some()).count(),
            2
        );
        let short_code = prompts
            .iter()
            .find(|p| p.id == "short_code")
            .expect("short_code");
        assert!(short_code.messages.is_none());
        assert_eq!(short_code.build_chat_messages().len(), 1);
        assert!(short_code.display_prompt().contains("Vec<i32>"));
    }

    #[test]
    fn rejects_malformed_duplicate_and_empty_prompts() {
        assert!(parse_prompts_jsonl("   \n\n").is_err());
        let bad_json = parse_prompts_jsonl("{not-json}").expect_err("bad json");
        assert!(bad_json.to_string().contains("line 1"));

        let dup = concat!(
            r#"{"id":"p1","prompt":"hello"}"#,
            "\n",
            r#"{"id":"p1","prompt":"world"}"#
        );
        assert!(parse_prompts_jsonl(dup)
            .expect_err("dup")
            .to_string()
            .contains("duplicate prompt id 'p1'"));

        let missing_body = r#"{"id":"empty_p"}"#;
        assert!(parse_prompts_jsonl(missing_body)
            .expect_err("missing")
            .to_string()
            .contains("messages"));
    }

    #[test]
    fn parses_valid_targets_and_rejects_bad_specs() {
        let specs = vec![
            "a=http://127.0.0.1:11434/,qwen2.5:1.5b".to_string(),
            "b=https://localhost:8081,org/model:q4_k_m".to_string(),
        ];
        let targets = parse_targets(&specs).expect("valid targets");
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].name, "a");
        assert_eq!(targets[0].base_url, "http://127.0.0.1:11434");
        assert_eq!(targets[0].model, "qwen2.5:1.5b");
        assert_eq!(targets[1].model, "org/model:q4_k_m");

        assert!(parse_targets(&[specs[0].clone()])
            .expect_err("single target")
            .to_string()
            .contains("at least 2"));
        assert!(parse_target_spec("missing_eq").is_err());
        assert!(parse_target_spec("a=http://127.0.0.1:11434").is_err());
        assert!(parse_target_spec("=http://127.0.0.1:11434,m").is_err());
        assert!(parse_target_spec("a=ftp://127.0.0.1:11434,m").is_err());
        assert!(parse_target_spec("a=http://,m").is_err());
        assert!(parse_target_spec("a=http://127.0.0.1:11434,").is_err());

        let dup = vec![
            "same=http://127.0.0.1:11434,m1".to_string(),
            "same=http://127.0.0.1:11435,m2".to_string(),
        ];
        assert!(parse_targets(&dup)
            .expect_err("dup name")
            .to_string()
            .contains("duplicate"));
    }
}
