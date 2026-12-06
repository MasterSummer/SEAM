#!/usr/bin/env python3
"""Crash-safe dynamic NPU card lease pool using POSIX fcntl.flock (no daemon).

Decouples concurrent agent workers from fixed NPU card assignments:
agents think, read KB, edit code, and compile without holding an NPU card, and
lease a free card on demand ONLY during actual NPU execution (fast_iter run,
mssanitizer, reference_audit, kernel_eval full).

Features:
  - OS-level fcntl.flock: SIGKILL / OOM / timeout automatically releases locks.
  - Fast vs Full lane isolation: reserves up to SEAM_NPU_FAST_RESERVE (default 2
    when >=4 cards) cards for short fast_iter/sanitizer runs so long `full`
    evaluations never starve interactive iterations.
  - Bad-card cooldown: transiently wedged cards can be cooled down for N seconds.
  - 100% backward compatible: passing an explicit numeric device (e.g. "3") to
    `npu_lease("3")` yields 3 immediately with zero locking overhead.

CLI usage:
  python3 src/scripts/npu_pool.py run -- python3 -c "import torch,torch_npu; print(torch.npu.is_available())"
  python3 src/scripts/npu_pool.py status
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterator

DEFAULT_CARDS = (0, 1, 2, 3, 4, 5, 6, 7)


def default_pool_dir() -> Path:
    env_dir = os.environ.get("SEAM_NPU_POOL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    preferred = Path("/opt/data/npu_kernelbench_runs")
    if preferred.is_dir() and os.access(preferred, os.W_OK):
        return preferred / ".npu_pool"
    return Path(tempfile.gettempdir()) / "seam_npu_pool"


def parse_cards(raw: str | None = None) -> list[int]:
    text = raw if raw is not None else os.environ.get("SEAM_NPU_POOL", "")
    if not text.strip():
        return list(DEFAULT_CARDS)
    cards: list[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            cid = int(tok)
        except ValueError:
            continue
        if cid not in cards:
            cards.append(cid)
    return cards or list(DEFAULT_CARDS)


def is_auto_device(device: object) -> bool:
    return str(device or "").strip().lower() in {"auto", "pool", ""}


def _cooldown_path(pool_dir: Path, card: int) -> Path:
    return pool_dir / f"card_{card}.cooldown"


def _card_lock_path(pool_dir: Path, card: int) -> Path:
    return pool_dir / f"card_{card}.lock"


def _full_slot_path(pool_dir: Path, slot: int) -> Path:
    return pool_dir / f"full_slot_{slot}.lock"


def mark_card_cooldown(
    card: int,
    seconds: int = 120,
    reason: str = "",
    pool_dir: Path | None = None,
) -> None:
    pdir = (pool_dir or default_pool_dir()).expanduser()
    pdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "card": int(card),
        "until": time.time() + max(1, int(seconds)),
        "reason": str(reason)[:200],
        "pid": os.getpid(),
    }
    try:
        _cooldown_path(pdir, int(card)).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def get_card_cooldown_remaining(card: int, pool_dir: Path | None = None) -> float:
    pdir = (pool_dir or default_pool_dir()).expanduser()
    path = _cooldown_path(pdir, int(card))
    if not path.is_file():
        return 0.0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rem = float(data.get("until") or 0.0) - time.time()
        return max(0.0, rem)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def _try_lock(path: Path) -> int | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None
    except OSError:
        os.close(fd)
        return None


def _write_lock_meta(fd: int, meta: dict) -> None:
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(meta, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError:
        pass


def _release_fd(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _default_fast_reserve(num_cards: int) -> int:
    raw = os.environ.get("SEAM_NPU_FAST_RESERVE", "").strip()
    if raw:
        try:
            return max(0, min(num_cards - 1, int(raw)))
        except ValueError:
            pass
    return 2 if num_cards >= 4 else 0


def kill_process_group(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Terminate an entire child process group (SIGTERM -> grace -> SIGKILL)."""
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=max(0.5, float(grace_s)))
        return
    except subprocess.TimeoutExpired:
        pass
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    else:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:  # noqa: BLE001
        pass


def install_sigterm_exit() -> None:
    """Convert SIGTERM into SystemExit(143) so context managers & finally blocks run cleanup."""
    def _handler(_signum, _frame):
        raise SystemExit(143)

    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):
        pass


def run_with_pg_timeout(
    cmd: list[str],
    *,
    cwd: Path | str | None = None,
    env: dict | None = None,
    timeout: float | None = None,
    capture_output: bool = True,
    grace_s: float = 10.0,
) -> tuple[int, str, str, bool]:
    """Run command in its own process group; kill entire group on timeout OR SIGTERM/KeyboardInterrupt."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.PIPE if capture_output else None,
        text=True if capture_output else None,
        start_new_session=True,
    )
    timed_out = False
    out_s = ""
    err_s = ""
    try:
        if capture_output:
            try:
                out_s, err_s = proc.communicate(timeout=timeout)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(proc, grace_s=grace_s)
                try:
                    out_s, err_s = proc.communicate(timeout=3.0)
                except Exception:  # noqa: BLE001
                    pass
                rc = 124
        else:
            try:
                rc = int(proc.wait(timeout=timeout))
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(proc, grace_s=grace_s)
                rc = 124
        return rc, out_s or "", err_s or "", timed_out
    except BaseException:
        if proc.poll() is None:
            kill_process_group(proc, grace_s=min(5.0, grace_s))
        raise


@contextlib.contextmanager
def acquire_npu(
    cards: list[int] | None = None,
    pool_dir: Path | None = None,
    kind: str = "fast",
    wait_timeout: float | None = None,
    fast_reserve: int | None = None,
    owner: str = "",
) -> Iterator[int]:
    """Acquire an exclusive flock lease on one NPU card from the pool."""
    card_list = list(cards) if cards else parse_cards()
    if not card_list:
        raise RuntimeError("NPU pool has no candidate cards")
    pdir = (pool_dir or default_pool_dir()).expanduser()
    pdir.mkdir(parents=True, exist_ok=True)
    timeout_s = (
        float(wait_timeout)
        if wait_timeout is not None
        else float(os.environ.get("SEAM_NPU_WAIT_TIMEOUT", "1800"))
    )
    reserve = _default_fast_reserve(len(card_list)) if fast_reserve is None else max(0, min(len(card_list) - 1, int(fast_reserve)))
    use_full_slots = (kind == "full") and reserve > 0 and len(card_list) > 1
    max_full_slots = max(1, len(card_list) - reserve)

    deadline = time.time() + max(0.1, timeout_s)
    card_fd: int | None = None
    slot_fd: int | None = None
    acquired_card: int | None = None

    try:
        while True:
            # 1. If this is a long 'full' job, first reserve a full-lane slot so fast jobs are never starved.
            if use_full_slots:
                for slot_i in range(max_full_slots):
                    slot_fd = _try_lock(_full_slot_path(pdir, slot_i))
                    if slot_fd is not None:
                        break
                if slot_fd is None:
                    if time.time() >= deadline:
                        raise TimeoutError(f"timed out waiting for full-lane NPU slot ({max_full_slots} busy)")
                    time.sleep(random.uniform(0.15, 0.5))
                    continue

            # 2. Try non-cooldown cards first (randomized order spreads wear evenly), then cooldown cards only if ALL are cooling.
            order = list(card_list)
            random.shuffle(order)
            healthy_order = [c for c in order if get_card_cooldown_remaining(c, pdir) <= 0.0]
            try_order = healthy_order if healthy_order else order

            for cid in try_order:
                fd = _try_lock(_card_lock_path(pdir, cid))
                if fd is not None:
                    card_fd = fd
                    acquired_card = cid
                    meta = {
                        "card": cid,
                        "kind": kind,
                        "pid": os.getpid(),
                        "owner": owner or Path(sys.argv[0]).name,
                        "acquired_at": round(time.time(), 2),
                    }
                    _write_lock_meta(card_fd, meta)
                    if slot_fd is not None:
                        _write_lock_meta(slot_fd, meta)
                    break

            if acquired_card is not None:
                break

            # Release full-lane slot before sleeping so we never deadlock or hoard a slot without a card.
            _release_fd(slot_fd)
            slot_fd = None
            if time.time() >= deadline:
                raise TimeoutError(f"timed out after {timeout_s:.1f}s waiting for a free NPU from {card_list}")
            time.sleep(random.uniform(0.15, 0.5))

        yield acquired_card
    finally:
        _release_fd(card_fd)
        _release_fd(slot_fd)


@contextlib.contextmanager
def npu_lease(
    device: str | int | None,
    kind: str = "fast",
    pool_dir: Path | None = None,
    cards: list[int] | None = None,
    wait_timeout: float | None = None,
    owner: str = "",
) -> Iterator[int]:
    """Yield explicit device id directly, or dynamically lease a card when device is 'auto'."""
    if not is_auto_device(device):
        yield int(str(device).strip())
        return
    with acquire_npu(
        cards=cards,
        pool_dir=pool_dir,
        kind=kind,
        wait_timeout=wait_timeout,
        owner=owner,
    ) as cid:
        yield cid


def pool_status(cards: list[int] | None = None, pool_dir: Path | None = None) -> dict:
    card_list = list(cards) if cards else parse_cards()
    pdir = (pool_dir or default_pool_dir()).expanduser()
    entries = []
    for cid in card_list:
        lp = _card_lock_path(pdir, cid)
        fd = _try_lock(lp) if pdir.is_dir() else None
        busy = False
        meta: dict = {}
        if pdir.is_dir():
            if fd is None:
                busy = True
                try:
                    meta = json.loads(lp.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    meta = {}
            else:
                _release_fd(fd)
        cd = round(get_card_cooldown_remaining(cid, pdir), 1)
        entries.append({
            "card": cid,
            "state": "busy" if busy else ("cooldown" if cd > 0 else "free"),
            "cooldown_s": cd,
            "holder": meta if busy else None,
        })
    return {"pool_dir": str(pdir), "cards": entries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", default="")
    parser.add_argument("--cards", default="")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="lease a free NPU card, set ASCEND_RT_VISIBLE_DEVICES, and run command")
    p_run.add_argument("--kind", choices=["fast", "full"], default="fast")
    p_run.add_argument("--wait-timeout", type=float, default=None)
    p_run.add_argument("--cmd-timeout", type=int, default=0)
    p_run.add_argument("--owner", default="cli")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    sub.add_parser("status", help="show live NPU pool lock & cooldown status")

    p_cd = sub.add_parser("cooldown", help="place a card into short cooldown")
    p_cd.add_argument("card", type=int)
    p_cd.add_argument("--seconds", type=int, default=120)
    p_cd.add_argument("--reason", default="manual")

    args = parser.parse_args()
    pdir = Path(args.pool_dir).expanduser() if args.pool_dir else default_pool_dir()
    cards = parse_cards(args.cards) if args.cards else parse_cards()

    if args.command == "status":
        print(json.dumps(pool_status(cards=cards, pool_dir=pdir), ensure_ascii=False, indent=2))
        return 0
    if args.command == "cooldown":
        mark_card_cooldown(args.card, seconds=args.seconds, reason=args.reason, pool_dir=pdir)
        print(json.dumps({"card": args.card, "cooldown_s": args.seconds, "pool_dir": str(pdir)}, ensure_ascii=False))
        return 0

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("npu_pool.py run requires a command after --", file=sys.stderr)
        return 2

    install_sigterm_exit()
    with acquire_npu(cards=cards, pool_dir=pdir, kind=args.kind, wait_timeout=args.wait_timeout, owner=args.owner) as card:
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(card)
        rc, _, _, _ = run_with_pg_timeout(
            cmd,
            env=env,
            timeout=args.cmd_timeout if args.cmd_timeout > 0 else None,
            capture_output=False,
        )
        return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
