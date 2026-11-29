"""Standard-library logging setup for a colored terminal and optional plain log file."""

import logging


def _elapsed(seconds):
    if seconds <= 60:
        return f"{seconds:.0f}s"
    if seconds <= 3600:
        return f"{seconds / 60:.1f}m"
    if seconds <= 86400:
        return f"{seconds / 3600:.1f}h"
    # Round first so 23.99 remaining hours carries into the next day.
    days, tenths = divmod(round(seconds / 360), 240)
    return f"{days}d {tenths / 10:.1f}h"


class ElapsedFormatter(logging.Formatter):
    _styles = {
        logging.DEBUG: "\x1b[90m",
        logging.INFO: "\x1b[1;34m",
        logging.WARNING: "\x1b[1;38;5;208m",
        logging.ERROR: "\x1b[1;31m",
        logging.CRITICAL: "\x1b[1;35m",
    }

    def __init__(self, *, color=False):
        super().__init__()
        self.color = color

    def format(self, record):
        timestamp = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        elapsed = _elapsed(record.relativeCreated / 1000)
        prefix = f"[{timestamp} | {record.levelname} | {elapsed} ]"
        message = super().format(record)
        style = self._styles.get(record.levelno) if self.color else None
        if not style:
            return f"{prefix} {message}"
        reset = "\x1b[0m"
        if record.levelno in (logging.INFO, logging.WARNING):
            return f"{style}{prefix}{reset} {message}"
        return f"{style}{prefix} {message}{reset}"


def configure_logging(log_file=None, *, level=logging.INFO, file_level=None, force=False):
    """Configure the root logger. Import logging near startup for accurate elapsed times."""
    console = logging.StreamHandler()
    is_terminal = getattr(console.stream, "isatty", lambda: False)()
    console.setLevel(level)
    console.setFormatter(ElapsedFormatter(color=is_terminal))
    handlers = [console]
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8", delay=True)
        file_handler.setLevel(level if file_level is None else file_level)
        file_handler.setFormatter(ElapsedFormatter())
        handlers.append(file_handler)
    logging.basicConfig(level=min(handler.level for handler in handlers), handlers=handlers, force=force)
