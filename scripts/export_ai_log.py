"""Export Claude Code session transcripts to markdown for the report's AI-usage appendix.

    python scripts/export_ai_log.py [--out report/ai_log.md] [--tools]

Reads ~/.claude/projects/<this project>/*.jsonl (one file per session) and writes
every user prompt and assistant reply in order. Tool calls are summarized in one
line each (add --tools to include their full inputs).
"""
import argparse
import json
from pathlib import Path

PROJ = Path.home() / ".claude/projects/-Users-andrewsun-Documents-ChatGPT-CompArchProj"


def text_of(content):
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        if c.get("type") == "text":
            parts.append(c["text"])
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/ai_log.md")
    ap.add_argument("--tools", action="store_true")
    args = ap.parse_args()
    lines = ["# Appendix: AI usage log", "",
             "Tool: Claude Code (Anthropic). Full prompts and responses, in order. "
             "Tool invocations are summarized.", ""]
    for f in sorted(PROJ.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
        lines += [f"## Session {f.stem[:8]}", ""]
        for raw in f.read_text().splitlines():
            try:
                e = json.loads(raw)
            except json.JSONDecodeError:
                continue
            msg = e.get("message") or {}
            role, content = msg.get("role"), msg.get("content")
            if e.get("type") == "user" and role == "user":
                if isinstance(content, list) and all(c.get("type") == "tool_result" for c in content):
                    continue  # tool output, not a prompt
                t = text_of(content).strip()
                if t and not t.startswith("<"):
                    lines += ["**Prompt:**", "", t, ""]
            elif e.get("type") == "assistant" and role == "assistant":
                for c in content or []:
                    if c.get("type") == "text" and c["text"].strip():
                        lines += ["**Response:**", "", c["text"].strip(), ""]
                    elif c.get("type") == "tool_use":
                        inp = c.get("input", {})
                        desc = inp.get("description") or inp.get("file_path") or inp.get("skill") or ""
                        lines.append(f"> _tool: {c.get('name')}_ {desc}")
                        if args.tools:
                            lines += ["```json", json.dumps(inp, indent=1)[:4000], "```"]
                lines.append("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
