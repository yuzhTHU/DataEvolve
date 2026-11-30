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

    def __init__(self, *, color=False, compact=False, tracebacks=True):
        super().__init__()
        self.color = color
        self.compact = compact
        self.tracebacks = tracebacks

    def format(self, record):
        if self.compact:
            prefix = self.formatTime(record, "%H:%M:%S")
            if record.levelno != logging.INFO:
                prefix += f" {record.levelname}"
        else:
            timestamp = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
            elapsed = _elapsed(record.relativeCreated / 1000)
            prefix = f"[{timestamp} | {record.levelname} | {elapsed} ]"
        if self.tracebacks or not record.exc_info:
            message = super().format(record)
        else:
            message = " ".join(record.getMessage().split())
            error = record.exc_info[1]
            reason = " ".join(str(error).split()) or type(error).__name__
            if reason not in message:
                message += f"：{reason}"
            if len(message) > 240:
                message = message[:239] + "…"
        style = self._styles.get(record.levelno) if self.color else None
        if not style:
            return f"{prefix} {message}"
        reset = "\x1b[0m"
        if record.levelno in (logging.INFO, logging.WARNING):
            return f"{style}{prefix}{reset} {message}"
        return f"{style}{prefix} {message}{reset}"


def configure_logging(log_file=None, *, level=logging.INFO, file_level=None, force=False, compact_console=False):
    """Configure the root logger. Import logging near startup for accurate elapsed times."""
    console = logging.StreamHandler()
    is_terminal = getattr(console.stream, "isatty", lambda: False)()
    console.setLevel(level)
    console.setFormatter(ElapsedFormatter(color=is_terminal, compact=compact_console,
                                         tracebacks=not compact_console or console.level <= logging.DEBUG))
    handlers = [console]
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8", delay=True)
        file_handler.setLevel(level if file_level is None else file_level)
        file_handler.setFormatter(ElapsedFormatter())
        handlers.append(file_handler)
    logging.basicConfig(level=min(handler.level for handler in handlers), handlers=handlers, force=force)
