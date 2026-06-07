"""Development entry point for `mcp dev`.

The MCP CLI imports file paths directly, so package-relative imports inside
`src/claude_higgsfield_mcp/server.py` fail if that file is passed to
`mcp dev`. Importing the package here keeps normal package resolution intact.
"""

from claude_higgsfield_mcp.server import mcp

