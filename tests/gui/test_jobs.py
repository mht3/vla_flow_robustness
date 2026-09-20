"""The job runner must not start a job while the previous job's on_done still runs."""

import threading
import time

from vla_flow_robustness.gui.common.jobs import JobRunner


def test_second_job_waits_for_on_done():
    rejected = []
    runner = JobRunner(on_reject=lambda name, busy: rejected.append(name))
    in_done, release = threading.Event(), threading.Event()

    def slow_done(_):
        in_done.set()
        release.wait(5)

    assert runner.submit("first", lambda p: 1, on_done=slow_done)
    assert in_done.wait(5)
    assert not runner.busy                      # previews may still run
    assert not runner.submit("second", lambda p: 2)
    assert rejected == ["second"]
    release.set()
    deadline = time.time() + 5
    while time.time() < deadline and not runner.submit("third", lambda p: 3):
        time.sleep(0.02)
    assert time.time() < deadline


def test_on_done_may_chain_a_job():
    runner = JobRunner()
    chained = threading.Event()
    runner.submit("first", lambda p: 1, on_done=lambda _: runner.submit("chained", lambda p: chained.set()))
    assert chained.wait(5)
