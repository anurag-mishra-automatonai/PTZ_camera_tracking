"""
Tests for lost_home_timer.py — the "no target for N seconds → go home"
behavior. Pure logic, no network or threading dependencies.

The timer is driven by an injected clock so tests are deterministic.
"""

import pytest
from lost_home_timer import LostHomeTimer


# ── Helper: a fake clock we can advance manually ─────────────────────────────
class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def now(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


# ── Defaults ─────────────────────────────────────────────────────────────────
class TestDefaults:
    def test_default_threshold_is_10_seconds(self):
        # Per the design decision: "lets set a persistent time (10 sec)"
        timer = LostHomeTimer()
        assert timer.threshold_seconds == 10.0

    def test_starts_not_lost(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now)
        assert timer.is_lost() is False

    def test_starts_with_no_pending_home_signal(self):
        timer = LostHomeTimer()
        assert timer.should_go_home() is False


# ── Confirmed lock behavior ──────────────────────────────────────────────────
class TestLockConfirmation:
    def test_confirm_lock_clears_lost_state(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        # Simulate prior loss
        timer.update(locked=False)
        clock.advance(5)
        timer.update(locked=False)
        # Now lock returns
        timer.update(locked=True)
        assert timer.is_lost() is False

    def test_confirm_lock_does_not_trigger_home_signal(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=True)
        assert timer.should_go_home() is False

    def test_repeated_lock_confirmations_are_idempotent(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now)
        for _ in range(100):
            timer.update(locked=True)
            clock.advance(0.033)  # 30 fps
        assert timer.should_go_home() is False


# ── Crossing the threshold ──────────────────────────────────────────────────
class TestThresholdCrossing:
    def test_briefly_lost_does_not_trigger_home(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(5.0)
        timer.update(locked=False)
        assert timer.should_go_home() is False

    def test_lost_past_threshold_triggers_home(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)         # first frame lost — starts timer
        clock.advance(10.1)                # past the threshold
        timer.update(locked=False)
        assert timer.should_go_home() is True

    def test_lost_exactly_at_threshold_triggers_home(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(10.0)
        timer.update(locked=False)
        assert timer.should_go_home() is True

    def test_custom_threshold_respected(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=3.0)
        timer.update(locked=False)
        clock.advance(3.1)
        timer.update(locked=False)
        assert timer.should_go_home() is True


# ── Single-shot signal — fires exactly once ──────────────────────────────────
class TestSingleShotBehavior:
    def test_home_signal_consumed_after_read(self):
        # consume_home_signal() must be idempotent — once consumed, returns False
        # until a new threshold crossing happens. Without this, every frame past
        # the threshold would re-send the home command, drowning the PTZ thread.
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        assert timer.consume_home_signal() is True
        # Second read — signal already fired, must not re-fire
        assert timer.consume_home_signal() is False
        assert timer.consume_home_signal() is False

    def test_should_go_home_does_not_consume(self):
        # Inspecting (should_go_home) must not consume the signal —
        # only consume_home_signal() does.
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        assert timer.should_go_home() is True
        assert timer.should_go_home() is True   # still pending
        timer.consume_home_signal()
        assert timer.should_go_home() is False  # now consumed

    def test_signal_can_re_fire_after_lock_returns_and_lost_again(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        # First loss → fire
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        assert timer.consume_home_signal() is True
        # Recovery
        timer.update(locked=True)
        # Second loss → must fire again
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        assert timer.consume_home_signal() is True


# ── Recovery during loss ─────────────────────────────────────────────────────
class TestRecoveryDuringLoss:
    def test_recovery_before_threshold_cancels_pending_home(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(8.0)
        timer.update(locked=True)   # bottle reappears
        clock.advance(5.0)
        timer.update(locked=False)  # then lost again
        # Only 5s into the new loss — should NOT fire
        assert timer.should_go_home() is False

    def test_recovery_then_loss_uses_fresh_timer(self):
        # The second loss must start counting from zero, not from the residue
        # of the first.
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(8.0)
        timer.update(locked=True)
        clock.advance(2.0)
        timer.update(locked=False)
        # 2s into new loss — must not trigger
        assert timer.should_go_home() is False


# ── Manual reset ─────────────────────────────────────────────────────────────
class TestManualReset:
    def test_reset_clears_lost_state_and_pending_signal(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        # Signal is pending
        assert timer.should_go_home() is True

        timer.reset()
        assert timer.should_go_home() is False
        assert timer.is_lost() is False

    def test_after_reset_behavior_is_fresh(self):
        clock = FakeClock()
        timer = LostHomeTimer(clock=clock.now, threshold_seconds=10.0)
        timer.update(locked=False)
        clock.advance(10.1)
        timer.update(locked=False)
        timer.reset()
        # Lose again — must take a full threshold from now
        timer.update(locked=False)
        clock.advance(5.0)
        timer.update(locked=False)
        assert timer.should_go_home() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
