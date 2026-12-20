"""Progress events, heartbeat reporting and benchmark worker diagnostics."""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _is_timeout_error_message(message: str) -> bool:
    text = str(message).strip().lower()
    if not text:
        return False
    return ("timed out after" in text) or ("hard-killed worker process" in text)


def _count_timeout_failures(failures: Sequence[Dict[str, Any]]) -> int:
    count = 0
    for item in failures:
        if _is_timeout_error_message(str(item.get("error", ""))):
            count += 1
    return int(count)


def _emit_progress_event(progress_queue: Optional[Any], payload: Dict[str, Any]) -> None:
    if progress_queue is None:
        return
    try:
        progress_queue.put_nowait(payload)
        return
    except Exception:
        pass
    try:
        progress_queue.put(payload, timeout=0.05)
    except Exception:
        # Progress telemetry must never break benchmark execution.
        pass


def _safe_progress_queue_depth(progress_queue: Any) -> str:
    try:
        depth = progress_queue.qsize()
    except Exception:
        return "na"
    try:
        depth_int = int(depth)
    except Exception:
        return "na"
    if depth_int < 0:
        return "na"
    return str(depth_int)


def _collect_descendant_wait_snapshot(max_items: int = 12) -> List[str]:
    """Capture a compact /proc-based wait-state snapshot for descendant processes."""
    try:
        max_items_int = max(1, int(max_items))
    except Exception:
        max_items_int = 12

    root_pid = int(os.getpid())
    parent_by_pid: Dict[int, int] = {}
    state_by_pid: Dict[int, str] = {}
    comm_by_pid: Dict[int, str] = {}

    try:
        proc_entries = list(os.listdir("/proc"))
    except Exception:
        return []

    for entry in proc_entries:
        if not str(entry).isdigit():
            continue
        pid = int(entry)
        stat_path = f"/proc/{pid}/stat"
        try:
            with open(stat_path, "r", encoding="utf-8", errors="replace") as fh:
                stat_line = fh.read().strip()
        except Exception:
            continue
        match = re.match(r"^(\d+)\s+\((.+)\)\s+([A-Za-z])\s+(\d+)\s+", stat_line)
        if match is None:
            continue
        try:
            ppid = int(match.group(4))
        except Exception:
            continue
        parent_by_pid[pid] = ppid
        state_by_pid[pid] = str(match.group(3))
        comm_by_pid[pid] = str(match.group(2))

    children: Dict[int, List[int]] = {}
    for pid, ppid in parent_by_pid.items():
        children.setdefault(int(ppid), []).append(int(pid))

    descendants: List[int] = []
    stack: List[int] = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = int(stack.pop())
        if pid in seen:
            continue
        seen.add(pid)
        descendants.append(pid)
        for child in children.get(pid, []):
            stack.append(int(child))

    if not descendants:
        return []

    rows: List[Tuple[int, int, str]] = []
    for pid in descendants:
        ppid = int(parent_by_pid.get(pid, -1))
        state = str(state_by_pid.get(pid, "?") or "?")
        comm = str(comm_by_pid.get(pid, "?") or "?")

        wchan = "-"
        try:
            with open(f"/proc/{pid}/wchan", "r", encoding="utf-8", errors="replace") as fh:
                wchan_raw = fh.read().strip()
            if wchan_raw:
                wchan = str(wchan_raw)
        except Exception:
            pass

        cmd = comm
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read()
            if raw:
                txt = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
                if txt:
                    cmd = txt
        except Exception:
            pass

        if len(cmd) > 180:
            cmd = cmd[:177] + "..."

        cmd_lc = cmd.lower()
        wchan_lc = wchan.lower()
        score = 0
        if "loky" in cmd_lc or "popen_loky_posix" in cmd_lc:
            score += 4
        if "futex" in wchan_lc or "poll" in wchan_lc:
            score += 3
        if state in {"D", "S"}:
            score += 2
        if pid == root_pid:
            score -= 1

        row = f"pid={pid} ppid={ppid} state={state} wchan={wchan} cmd={cmd}"
        rows.append((score, pid, row))

    rows.sort(key=lambda item: (-int(item[0]), int(item[1])))
    return [row for _, _, row in rows[:max_items_int]]


def monitor_progress(
    progress_queue: Any,
    stop_event: threading.Event,
    total_tasks: int,
    heartbeat_sec: float,
    watchdog_sec: float,
    stall_watchdog_sec: float,
    *,
    collect_snapshot: Callable[..., List[str]],
) -> None:
    heartbeat = float(heartbeat_sec)
    if not np.isfinite(heartbeat) or heartbeat <= 0.0:
        heartbeat = 60.0
    heartbeat = max(5.0, heartbeat)

    watchdog = float(watchdog_sec)
    if not np.isfinite(watchdog) or watchdog < 0.0:
        watchdog = 0.0

    stall_watchdog = float(stall_watchdog_sec)
    if not np.isfinite(stall_watchdog) or stall_watchdog < 0.0:
        stall_watchdog = 0.0

    running: Dict[Tuple[str, int], Dict[str, Any]] = {}
    warned_stages: Dict[Tuple[str, int], int] = {}
    completed = 0
    last_heartbeat = time.time()
    last_completion_ts = last_heartbeat
    stall_warn_stage = 0
    idle_cycles = 0

    def _task_key(evt: Dict[str, Any]) -> Tuple[str, int]:
        ds_id = str(evt.get("dataset_id", "unknown"))
        try:
            seed_val = int(evt.get("seed", -1))
        except Exception:
            seed_val = -1
        return (ds_id, seed_val)

    def _elapsed(start_ts: float, now_ts: float) -> float:
        try:
            return max(0.0, float(now_ts) - float(start_ts))
        except Exception:
            return 0.0

    def _oldest_running(now_ts: float, limit: int = 3) -> str:
        if not running:
            return "none"
        ranked = sorted(
            running.items(),
            key=lambda item: _elapsed(float(item[1].get("start_ts", now_ts)), now_ts),
            reverse=True,
        )
        out: List[str] = []
        for (ds_id, seed_val), state in ranked[: max(1, int(limit))]:
            tier = str(state.get("tier", "?"))
            elapsed_sec = _elapsed(float(state.get("start_ts", now_ts)), now_ts)
            out.append(f"{ds_id}[{tier}] seed={seed_val} {elapsed_sec:.0f}s")
        return "; ".join(out)

    def _handle_event(evt: Dict[str, Any], now_ts: float) -> None:
        nonlocal completed, last_completion_ts, stall_warn_stage
        event_name = str(evt.get("event", "")).strip().lower()
        ds_id, seed_val = _task_key(evt)
        key = (ds_id, seed_val)

        if event_name == "task_start":
            tier = str(evt.get("tier", "?"))
            pid = evt.get("pid")
            start_ts = float(evt.get("ts", now_ts) or now_ts)
            running[key] = {"start_ts": start_ts, "tier": tier}
            warned_stages[key] = 0
            if pid is None:
                print(f"[task-start] dataset={ds_id} tier={tier} seed={seed_val}", flush=True)
            else:
                print(
                    f"[task-start] dataset={ds_id} tier={tier} seed={seed_val} pid={pid}",
                    flush=True,
                )
            return

        if event_name == "task_done":
            state = running.pop(key, None)
            warned_stages.pop(key, None)
            completed += 1
            tier = str(evt.get("tier", (state or {}).get("tier", "?")))
            rows_count = int(evt.get("rows_count", 0) or 0)
            failures_count = int(evt.get("failures_count", 0) or 0)
            timeout_failures = int(evt.get("timeout_failures", 0) or 0)
            status = str(evt.get("status", "ok") or "ok")
            if "elapsed_sec" in evt and evt.get("elapsed_sec") is not None:
                elapsed_sec = float(evt.get("elapsed_sec", 0.0) or 0.0)
            elif state is not None:
                elapsed_sec = _elapsed(float(state.get("start_ts", now_ts)), now_ts)
            else:
                elapsed_sec = 0.0
            last_completion_ts = float(now_ts)
            stall_warn_stage = 0
            print(
                f"[task-done] dataset={ds_id} tier={tier} seed={seed_val} "
                f"status={status} elapsed={elapsed_sec:.1f}s rows={rows_count} "
                f"failures={failures_count} timeout_failures={timeout_failures}",
                flush=True,
            )
            return

        if event_name in {"config_timeout", "config_error"}:
            cfg = str(evt.get("config", "unknown"))
            err = str(evt.get("error", "")).replace("\n", " ").strip()
            if len(err) > 220:
                err = err[:217] + "..."
            print(
                f"[{event_name}] dataset={ds_id} seed={seed_val} config={cfg} error={err}",
                flush=True,
            )

    while True:
        now = time.time()
        remaining = heartbeat - (now - last_heartbeat)
        poll_timeout = min(1.0, max(0.05, remaining))
        evt: Optional[Dict[str, Any]] = None
        try:
            raw = progress_queue.get(timeout=poll_timeout)
            if isinstance(raw, dict):
                evt = raw
            idle_cycles = 0
        except queue.Empty:
            idle_cycles += 1
        except Exception:
            idle_cycles += 1

        now = time.time()
        if evt is not None:
            _handle_event(evt, now)

        if now - last_heartbeat >= heartbeat:
            no_completion_sec = max(0.0, float(now - last_completion_ts))
            print(
                f"[heartbeat] completed={completed}/{total_tasks} running={len(running)} "
                f"oldest={_oldest_running(now)} no_done_for={no_completion_sec:.0f}s",
                flush=True,
            )
            last_heartbeat = now

        if watchdog > 0.0 and running:
            for key, state in list(running.items()):
                elapsed_sec = _elapsed(float(state.get("start_ts", now)), now)
                stage = int(elapsed_sec // watchdog)
                prev = int(warned_stages.get(key, 0) or 0)
                if stage >= 1 and stage > prev:
                    warned_stages[key] = stage
                    ds_id, seed_val = key
                    tier = str(state.get("tier", "?"))
                    print(
                        f"[watchdog] dataset={ds_id} tier={tier} seed={seed_val} "
                        f"running_for={elapsed_sec:.1f}s threshold={watchdog:.1f}s stage={stage}",
                        flush=True,
                    )

        if stall_watchdog > 0.0 and running:
            no_completion_sec = max(0.0, float(now - last_completion_ts))
            stage = int(no_completion_sec // stall_watchdog)
            if stage >= 1 and stage > stall_warn_stage:
                stall_warn_stage = int(stage)
                print(
                    f"[stall-watchdog] no task completion for {no_completion_sec:.1f}s "
                    f"completed={completed}/{total_tasks} running={len(running)} "
                    f"queue_depth={_safe_progress_queue_depth(progress_queue)} "
                    f"oldest={_oldest_running(now)} stage={stage}",
                    flush=True,
                )
                snapshot = collect_snapshot(max_items=12)
                if snapshot:
                    for line in snapshot:
                        print(f"[stall-watchdog] process {line}", flush=True)
                else:
                    print("[stall-watchdog] process snapshot unavailable", flush=True)
        elif not running:
            stall_warn_stage = 0
            last_completion_ts = float(now)

        if stop_event.is_set():
            drained_any = False
            while True:
                try:
                    raw = progress_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break
                if isinstance(raw, dict):
                    _handle_event(raw, time.time())
                drained_any = True
            if drained_any:
                idle_cycles = 0
                continue
            if not running and idle_cycles >= 2:
                break
            if idle_cycles >= 10:
                for (ds_id, seed_val), state in list(running.items()):
                    elapsed_sec = _elapsed(float(state.get("start_ts", time.time())), time.time())
                    tier = str(state.get("tier", "?"))
                    print(
                        f"[task-unknown] dataset={ds_id} tier={tier} seed={seed_val} "
                        f"no completion event observed; elapsed={elapsed_sec:.1f}s",
                        flush=True,
                    )
                break
