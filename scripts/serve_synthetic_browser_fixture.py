"""Serve a disposable, independently invented workspace for real browser tests.

Reuses the existing shape/observation generator and production workspace APIs.
No historical package, annotation record, model, approval or Final is loaded.
"""

from __future__ import annotations

import argparse
import json
import signal
import tempfile
import threading
from pathlib import Path

from redactor import review_workspace
from scripts.generate_synthetic_demo import generate_demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    output_root = args.output_root.resolve()
    if output_root.is_relative_to(repository):
        parser.error("--output-root must be outside the repository")
    output_root.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())

    # TemporaryDirectory removes only this newly created child, never the
    # caller's output root or any pre-existing workspace.
    with tempfile.TemporaryDirectory(prefix="synthetic-workspace-", dir=output_root) as name:
        root = Path(name)
        manifest = generate_demo(root)
        assert manifest["external_media_used"] is False
        assert manifest["model_inference_performed"] is False
        server = review_workspace.serve_workspace(root / manifest["workspace"], port=0)
        try:
            print(
                "SYNTHETIC_FIXTURE_READY "
                + json.dumps(
                    {
                        "url": f"http://127.0.0.1:{server.server_address[1]}",
                        "caseId": "case",
                        # Only this newly generated workspace is exposed for read-only
                        # artifact assertions and the supported production reopen API.
                        "workspacePath": str(root / manifest["workspace"]),
                    }
                ),
                flush=True,
            )
            stop.wait()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
