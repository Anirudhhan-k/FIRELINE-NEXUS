"""Root Streamlit entry point for THE FIRELINE."""

import asyncio
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _install_scoped_proactor_disconnect_filter() -> None:
    """Suppress expected Windows ProactorEventLoop client-disconnect noise (WinError 10054) only."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if getattr(loop, "_fireline_disconnect_filter_installed", False):
        return
    previous_handler = loop.get_exception_handler()

    def _handler(target_loop: asyncio.AbstractEventLoop, context: dict) -> None:
        exc = context.get("exception")
        msg = str(context.get("message", ""))
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            if "_call_connection_lost" in msg or "Proactor" in str(context.get("transport", "")):
                return
        if previous_handler is not None:
            previous_handler(target_loop, context)
        else:
            target_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)
    setattr(loop, "_fireline_disconnect_filter_installed", True)


_install_scoped_proactor_disconnect_filter()

from nexus_ui import run_nexus_app  # noqa: E402

run_nexus_app()
