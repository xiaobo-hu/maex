"""检查逐局规划、核验和动作执行区间。"""

from bisect import bisect_right
from collections import Counter


def verify_serial_timing(trace: dict) -> Counter:
    """复核串行区间，并确认 VLA 请求只在动作块内发出。"""
    details = trace["episode"]["details"]
    timing = trace["timing"]
    first, last = timing["first_observation_at"], timing["terminated_at"]
    phases = Counter()
    intervals = []
    pending = None
    previous = first
    for event in details["journal"]:
        if event["event"] == "serial_job_start":
            if pending is not None or not previous <= event["at"] <= last:
                raise ValueError("Overlapping or out-of-order serial work")
            pending = event
        elif event["event"] == "serial_job_end":
            if pending is None or pending["phase"] != event["phase"] or event["at"] < pending["at"]:
                raise ValueError("Unpaired serial work interval")
            phase = event["phase"]
            if phase != "motion" and pending["physical_step"] != event["physical_step"]:
                raise ValueError("Physical motion during a semantic request")
            phases[phase] += 1
            intervals.append((pending["at"], event["at"], phase))
            previous = event["at"]
            pending = None
    if pending is not None or not intervals:
        raise ValueError("Missing serial work interval")

    starts = [start for start, _, _ in intervals]
    for sent in timing["vla_sent_at"]:
        i = bisect_right(starts, sent) - 1
        if i < 0 or intervals[i][2] != "motion" or not sent <= min(last, intervals[i][1]):
            raise ValueError("VLA request outside a serial motion interval")
    counts = details["model_calls"]
    if phases["verify"] != counts["observer"] or sum(phases[name] for name in ("initial", "expand", "recover")) != counts["planner"]:
        raise ValueError("Serial intervals do not match the recorded model calls")
    return phases
