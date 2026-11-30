import io
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from src.utils.log_format import configure_logging
from src.utils.progress import report_progress


class SearchLoggingTest(unittest.TestCase):
    def test_compact_console_keeps_errors_readable_and_file_contains_traceback(self):
        for level in ("INFO", "DEBUG"):
            with self.subTest(level=level), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "run.log"
                with patch("src.utils.log_format.logging.basicConfig") as setup:
                    configure_logging(path, level=level, file_level="DEBUG", compact_console=True)
                console, file = setup.call_args.kwargs["handlers"]
                self.addCleanup(file.close)
                screen = io.StringIO()
                console.setStream(screen)
                logger = logging.Logger("test", level=logging.DEBUG)
                logger.addHandler(console)
                logger.addHandler(file)
                logger.info("开始评估")
                try:
                    raise ValueError("缺少所需列\n" + "具体原因" * 120)
                except ValueError:
                    logger.exception("搜索失败")
                output = screen.getvalue()
                self.assertRegex(output, r"^\d\d:\d\d:\d\d 开始评估")
                self.assertIn("缺少所需列", output)
                self.assertEqual("Traceback" in output, level == "DEBUG")
                if level == "INFO":
                    self.assertEqual(len(output.splitlines()), 2)
                    self.assertLess(len(output.splitlines()[1]), 260)
                self.assertNotIn("\x1b", output)
                self.assertIn("Traceback", path.read_text())

    def test_phase_changed_just_before_tick_waits_its_full_interval(self):
        logger = Mock()
        with patch("src.utils.progress.Thread") as thread, patch("src.utils.progress.Event") as event, \
             patch("src.utils.progress.monotonic", side_effect=[0., 29., 30., 59.]):
            with report_progress("初始阶段", interval=30, logger=logger) as update:
                update("新的阶段")
                event.return_value.wait.side_effect = [False, False, True]
                thread.call_args.kwargs["target"]()
        logger.info.assert_called_once_with("%s，已用 %s 秒", "新的阶段", "30")
        self.assertEqual(event.return_value.wait.call_args_list, [call(30), call(29), call(30)])
