"""Call a local MCP tool through stdio for debugging.

Examples:
    python scripts/debug_mcp_tool.py list_tools
    python scripts/debug_mcp_tool.py auth_status
    python scripts/debug_mcp_tool.py generate_image '{"prompt":"red cube","aspect_ratio":"1:1","resolution":"1k","wait":true}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMMAND = ROOT / ".venv" / "bin" / "claude-higgsfield-mcp"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", help="Tool name, or list_tools")
    parser.add_argument(
        "arguments",
        nargs="?",
        default="{}",
        help="JSON object with tool arguments",
    )
    parser.add_argument(
        "--command",
        default=str(DEFAULT_COMMAND),
        help="MCP server command to launch",
    )
    return parser.parse_args()


def _load_dotenv(path: Path) -> dict[str, str]:
    env = os.environ.copy()
    if not path.exists():
        return env

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        env.setdefault(key.strip(), value)
    return env


def _json_default(value: Any) -> str:
    return repr(value)


async def _main() -> None:
    args = _parse_args()

    try:
        tool_args = json.loads(args.arguments)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON arguments: {exc}") from exc

    if not isinstance(tool_args, dict):
        raise SystemExit("Tool arguments must be a JSON object")

    server = StdioServerParameters(
        command=args.command,
        args=[],
        cwd=ROOT,
        env=_load_dotenv(ROOT / ".env"),
    )

    async with stdio_client(server, errlog=sys.stderr) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            if args.tool == "list_tools":
                result = await session.list_tools()
            else:
                result = await session.call_tool(args.tool, tool_args)

            print(json.dumps(result.model_dump(), indent=2, default=_json_default))


if __name__ == "__main__":
    asyncio.run(_main())
