# /graphify

Index the folder you are in from Claude Code, then ask questions across every folder you
have indexed.

1. Clone this repository and run `./install.sh` once.
2. `export OGR_HOME=/path/to/oragraphrag`
3. Copy this folder to `~/.claude/skills/graphify` to have the command in every project.
4. In any project, type `/graphify`.

Each folder gets its own `source_id`. `oragraphrag query` searches all of them, and
`--source /path/to/folder` searches one.
