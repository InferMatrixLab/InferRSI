"""Expose one issued Indexer ticket as a stdio MCP tool. Install mcp>=1,<2 in the host."""

import argparse
import json
import subprocess
import sys

from mcp.server.fastmcp import FastMCP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--ticket", required=True)
    args = parser.parse_args()
    server = FastMCP("delegated-indexer")

    @server.tool()
    def prepare_find() -> dict:
        """Prepare the host's fixed Find query and return its receipt reference and hit count."""
        reply = subprocess.run(
            [sys.executable, "-m", "inferrsi", "session", "indexer-ticket", "prepare",
             "--session", args.session, "--ticket", args.ticket],
            capture_output=True, check=False, timeout=120,
        )
        if reply.returncode:
            raise ValueError("Indexer preparation failed; ask the host to check the ticket")
        return json.loads(reply.stdout)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
