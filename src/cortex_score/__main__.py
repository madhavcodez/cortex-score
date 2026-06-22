"""Enable ``python -m cortex_score``.

Thin shim that forwards to the Typer CLI in ``cortex_score.cli`` so the
module-execution form works the same as the installed ``cortex-score``
entry point. The CLI degrades gracefully (exit code 2 with an install
hint) when the optional ``[cli]`` extra is absent.
"""

from __future__ import annotations

import sys

from cortex_score.cli import app

if __name__ == "__main__":
    sys.exit(app())
