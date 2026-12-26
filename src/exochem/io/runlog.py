"""``run.log``: a copy of everything a run prints, including warnings and a traceback if it fails."""
from __future__ import annotations

import contextlib
import os
import sys
import traceback


class _Tee:
    """Writes to the screen (or wherever the stream already goes) and to the log file."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _goes_to(stream, path) -> bool:
    """True if the shell already redirects ``stream`` into ``path`` (``exochem run ... > run.log``)."""
    try:
        return os.path.samestat(os.fstat(stream.fileno()), os.stat(path))
    except (OSError, ValueError, AttributeError):
        return False


@contextlib.contextmanager
def run_log(path):
    """Copy standard output and standard error to ``path`` (overwritten by each run)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if _goes_to(sys.stdout, path):
        yield
        return
    with open(path, "w", buffering=1) as log:          # line-buffered: the log can be followed while the model runs
        try:
            with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
                yield
        except BaseException:                          # also Ctrl-C
            traceback.print_exc(file=log)
            raise
