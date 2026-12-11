"""One program through the oracles, as the worker, the shrinker and replay all run it: with a time limit, and every
outcome turned into (report, finding description or None)."""
from __future__ import annotations

import signal

from fuzzing.findings import describe
from fuzzing.oracles import Choices, Report, run
from marble_quantum.diagnostics import MarbleError


class Timeout(BaseException):
    """The time limit. Not an Exception, so that no `except Exception` in the front end (range analysis catches every
    Exception) can swallow it."""


def _alarm(signum, frame):
    raise Timeout()


def execute(src: str, choices: Choices, timeout: float) -> tuple[Report, dict | None]:
    report = Report()
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    desc = None
    try:
        run(src, choices, report)
    except Timeout:
        desc = {'oracle': 'timeout', 'type': 'Timeout', 'frame': '', 'head': f'no answer within the time limit, in '
                f'{report.stage}', 'message': f'over {timeout:.0f} s, in {report.stage}', 'traceback': ''}
    except MarbleError:
        pass                                    # an error, a refusal or a warning: no finding
    except BaseException as e:                  # noqa: BLE001 - a crash is what this looks for
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        desc = describe(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    if desc is not None:
        desc['stage'] = report.stage
    return report, desc
