"""The guides for other agent tools are copies of CLAUDE.md; they drifted apart once."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agents_md_and_gemini_md_mirror_claude_md():
    claude = (ROOT / "CLAUDE.md").read_bytes()
    for name in ("AGENTS.md", "GEMINI.md"):
        mirror = ROOT / name
        if mirror.exists():
            assert mirror.read_bytes() == claude, f"{name} differs from CLAUDE.md"
