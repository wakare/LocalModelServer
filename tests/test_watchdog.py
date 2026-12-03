from __future__ import annotations

import json

from local_model_service import watchdog


class Calls:
    def __init__(self, image="localmodelservice.exe", answers=True):
        self.image, self.answers = image, answers
        self.launched = self.killed = self.probed = 0

    def probe(self):
        self.probed += 1
        if not self.answers:
            raise TimeoutError("timed out")

    def launch(self):
        self.launched += 1

    def kill(self, pid):
        self.killed += 1

    def run(self, path):
        return watchdog.check(path, probe=self.probe, launch=self.launch,
                              image=lambda pid: self.image, kill=self.kill)


def control(path, pid=1234):
    (path / "control.json").write_text(json.dumps({"pid": pid, "instance_id": "x", "token": "t"}))


def test_a_service_stopped_on_purpose_is_left_alone(tmp_path):
    calls = Calls(image=None)
    assert calls.run(tmp_path) == "stopped"
    assert calls.launched == calls.probed == 0


def test_a_healthy_service_is_only_probed(tmp_path):
    control(tmp_path)
    calls = Calls()
    assert calls.run(tmp_path) == "ok"
    assert calls.probed == 1 and calls.launched == 0 and calls.killed == 0


def test_a_dead_service_is_started_again(tmp_path):
    control(tmp_path)
    calls = Calls(image=None)
    assert calls.run(tmp_path).startswith("restarted")
    assert calls.launched == 1 and calls.killed == 0
    assert not (tmp_path / "control.json").exists()
    assert "gone" in (tmp_path / "watchdog.log").read_text(encoding="utf-8")


def test_a_reused_pid_of_another_program_counts_as_dead(tmp_path):
    control(tmp_path)
    calls = Calls(image="notepad.exe")
    assert calls.run(tmp_path).startswith("restarted") and calls.launched == 1


def test_a_hung_service_is_killed_after_three_silent_checks(tmp_path):
    control(tmp_path)
    calls = Calls(answers=False)
    assert calls.run(tmp_path).startswith("slow 1/")
    assert calls.run(tmp_path).startswith("slow 2/")
    assert calls.launched == 0 and calls.killed == 0
    assert calls.run(tmp_path).startswith("restarted")
    assert calls.killed == 1 and calls.launched == 1
    assert not (tmp_path / "watchdog.json").exists()


def test_an_answer_resets_the_silent_count(tmp_path):
    control(tmp_path)
    calls = Calls(answers=False)
    calls.run(tmp_path)
    calls.run(tmp_path)
    calls.answers = True
    assert calls.run(tmp_path) == "ok"
    calls.answers = False
    assert calls.run(tmp_path).startswith("slow 1/")


def test_a_failed_start_is_logged_and_retried_next_time(tmp_path):
    control(tmp_path)
    calls = Calls(image=None)

    def broken():
        raise RuntimeError("port busy")
    assert watchdog.check(tmp_path, probe=calls.probe, launch=broken,
                          image=lambda pid: None).startswith("restart failed")
    assert "port busy" in (tmp_path / "watchdog.log").read_text(encoding="utf-8")


def test_process_image_sees_this_process(tmp_path):
    import os
    assert watchdog.process_image(os.getpid()) in watchdog.IMAGES
    assert watchdog.process_image(2**22 + 3) is None


def test_a_failed_restart_keeps_retrying_until_the_service_runs(tmp_path):
    # 2026-12-03: the drive with the model was missing at boot, the first start failed, and the
    # next checks saw no control.json and took it for a stop on purpose.
    control(tmp_path)
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("模型文件不存在")
        control(tmp_path, pid=999)

    def run():
        return watchdog.check(
            tmp_path, probe=lambda: None, launch=flaky,
            image=lambda pid: None if pid == 1234 else "localmodelservice.exe",
        )
    assert run().startswith("restart failed")
    assert run().startswith("restart failed")
    assert run().startswith("restarted")
    assert run() == "ok"
    assert len(attempts) == 3
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2 and "retrying" in log[0] and "started again" in log[1]


def test_a_failed_start_at_login_is_retried(tmp_path):
    watchdog.mark_failed_start(tmp_path, "Strata 模型文件不存在：E:/x.gguf")
    calls = Calls()
    assert calls.run(tmp_path).startswith("restarted") and calls.launched == 1
    assert calls.run(tmp_path) == "stopped"  # the fake launch writes no control.json
