import sys

import loguru


def setup_logging():
    loguru.logger.remove()
    loguru.logger.add("genscen.log", level="DEBUG")
    loguru.logger.add(sys.stdout, level="INFO")
    loguru.logger.info("Logging is set up.")
