#!/usr/bin/env python3
"""Internet-like synthetic traffic on top of iperf3.

Usage:
    python3 traffic_generator.py <profile> [--dry-run] [--seed N]
                                 [--dest IP] [--port-count N]

What makes it resemble real traffic
-----------------------------------
* Flows arrive as a Poisson process (random gaps) instead of in fixed waves.
  The arrival rate is modulated every WINDOW seconds, so load is bursty.
* Flow sizes are heavy tailed: lots of tiny web-like transfers, a few huge
  downloads that carry most of the bytes.
* Different application classes behave differently (see CLASSES below):
  short unthrottled TCP transfers, rate-limited TCP streams, bulk TCP, and
  UDP voice/video with realistic packet sizes and rates.
* TCP is ~99% of bytes, UDP is a large share of flows but a small share of
  bytes, like on real links.

Everything random is drawn up front from a seeded generator, so the same
profile and seed always give the same schedule.

Each flow uses a port from a pool (5201..5201+port-count-1) and returns it
when done, so the sink only needs port-count iperf3 servers, not one per flow.
"""
import argparse
import asyncio
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

DESTINATION = "10.10.5.2"
OUTPUT = Path("traffic_results")
PORT_FIRST = 5201
PORT_COUNT = 300
WINDOW = 10           # seconds per load-modulation window
SEED = 42


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def lognorm(r, median, sigma):
    return r.lognormvariate(math.log(median), sigma)


# --------------------------------------------------------------------------
# Application classes. Each returns the iperf3 arguments for one flow, its
# protocol, the data it will offer (bits) and an estimated duration (s).
# --------------------------------------------------------------------------

def timed(proto, args, rate, dur):
    return {"proto": proto, "args": args, "bits": rate * dur, "dur": dur}


def web(r):
    """Short unthrottled TCP transfer: page, API call, image. Median ~30 KB."""
    size = clamp(lognorm(r, 30e3, 1.2), 4e3, 3e6)
    return {"proto": "TCP", "args": ["-n", str(int(size)), "-l", "4K"],
            "bits": size * 8, "dur": size * 8 / 100e6 + 0.05}


def download(r):
    """Bulk TCP transfer with a Pareto (heavy) tail: updates, files, images."""
    size = min(400e6, 2e6 * r.paretovariate(1.2))
    return {"proto": "TCP", "args": ["-n", str(int(size))],
            "bits": size * 8, "dur": size * 8 / 100e6 + 0.05}


def stream(r):
    """Video streaming: TCP paced at the video bitrate for tens of seconds."""
    rate = r.choices([1.5e6, 3e6, 5e6, 8e6, 16e6], weights=[2, 3, 3, 2, 1])[0]
    dur = int(clamp(lognorm(r, 45, 0.7), 15, 150))
    return timed("TCP", ["-t", str(dur), "-b", str(int(rate))], rate, dur)


def backup(r):
    """Long-lived, fast TCP transfer: backup, replication, large upload."""
    rate = r.choice([100e6, 200e6, 400e6])
    dur = int(clamp(lognorm(r, 40, 0.5), 15, 90))
    return timed("TCP", ["-t", str(dur), "-b", str(int(rate))], rate, dur)


def voip(r):
    """Voice call: UDP, 160 byte packets at 50 packets/s (about 64-96 kbit/s)."""
    rate = r.choice([64e3, 96e3])
    dur = int(clamp(lognorm(r, 30, 0.9), 10, 120))
    return timed("UDP", ["-u", "-t", str(dur), "-b", str(int(rate)), "-l", "160"],
                 rate, dur)


def videocall(r):
    """Video conference: UDP, 1200 byte packets at 0.8-2.5 Mbit/s."""
    rate = r.choice([0.8e6, 1.5e6, 2.5e6])
    dur = int(clamp(lognorm(r, 60, 0.6), 20, 150))
    return timed("UDP", ["-u", "-t", str(dur), "-b", str(int(rate)), "-l", "1200"],
                 rate, dur)


CLASSES = {
    "web": web, "download": download, "stream": stream,
    "backup": backup, "voip": voip, "videocall": videocall,
}
CLASS_ORDER = list(CLASSES)

# --------------------------------------------------------------------------
# Profiles. "rates" are mean flow arrivals per second for each class.
# "burst" is the spread of the per-window load multiplier (0 = steady).
# "surge" multiplies selected class rates for a stretch of the run.
# Rough target load on a path that carries ~800 Mbit/s:
#   baseline ~8%, normal ~30%, heavy ~100% (saturating), surge = normal
# plus a flash crowd in the middle of the run. The dry run prints the real numbers.
# --------------------------------------------------------------------------
PROFILES = {
    "baseline": {
        "duration": 90, "burst": 0.3,
        "rates": {"web": 3, "download": 0.1, "stream": 0.2,
                  "voip": 0.1, "videocall": 0.03},
    },
    "normal": {
        "duration": 150, "burst": 0.4,
        "rates": {"web": 5, "download": 0.5, "stream": 0.8,
                  "voip": 0.5, "videocall": 0.1},
    },
    "heavy": {
        "duration": 180, "burst": 0.4,
        "rates": {"web": 10, "download": 1.0, "stream": 1.8,
                  "voip": 0.8, "videocall": 0.2, "backup": 0.05},
    },
    "surge": {
        "duration": 180, "burst": 0.3,
        "rates": {"web": 5, "download": 0.5, "stream": 0.8,
                  "voip": 0.5, "videocall": 0.1},
        "surge": {"start": 60, "length": 40,
                  "mult": {"web": 4, "download": 4, "stream": 3}},
    },
}


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------

def build_schedule(cfg, rng):
    entries = []
    sigma = cfg.get("burst", 0.0)
    surge = cfg.get("surge")
    total = cfg["duration"]
    for w in range(math.ceil(total / WINDOW)):
        w0, w1 = w * WINDOW, min((w + 1) * WINDOW, total)
        # Mean-1 lognormal multiplier: some windows busy, some quiet.
        common = rng.lognormvariate(-sigma ** 2 / 2, sigma) if sigma else 1.0
        for name in CLASS_ORDER:
            rate = cfg["rates"].get(name, 0) * common
            if surge and surge["start"] <= w0 < surge["start"] + surge["length"]:
                rate *= surge["mult"].get(name, 1)
            if rate <= 0:
                continue
            t = w0
            while True:
                t += rng.expovariate(rate)
                if t >= w1:
                    break
                entries.append({"t": t, "cls": name, **CLASSES[name](rng)})
    entries.sort(key=lambda e: e["t"])
    for i, e in enumerate(entries):
        e["id"] = i
    return entries


def summarise(profile, cfg, schedule, seed, port_count):
    total = cfg["duration"]
    print(f"Profile '{profile}': {total} s of arrivals, "
          f"{len(schedule)} flows scheduled (seed {seed})")
    print(f"{'class':<10} {'proto':<5} {'flows':>6} {'planned MB':>11} "
          f"{'avg offered Mb/s':>17}")
    all_bits = 0.0
    for name in CLASS_ORDER:
        sel = [e for e in schedule if e["cls"] == name]
        if not sel:
            continue
        bits = sum(e["bits"] for e in sel)
        all_bits += bits
        print(f"{name:<10} {sel[0]['proto']:<5} {len(sel):>6} "
              f"{bits / 8e6:>11.1f} {bits / total / 1e6:>17.1f}")
    events = sorted([(e["t"], 1) for e in schedule] +
                    [(e["t"] + e["dur"], -1) for e in schedule])
    cur = peak = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    print(f"Total offered load ~{all_bits / total / 1e6:.0f} Mb/s on average; "
          f"estimated peak concurrent flows ~{peak}")
    if peak > port_count:
        print(f"WARNING: estimated peak ({peak}) exceeds the port pool "
              f"({port_count}); some flows will wait for a free port.")


def write_schedule(schedule):
    with (OUTPUT / "schedule.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class", "start_s", "proto", "planned_bits", "iperf3_args"])
        for e in schedule:
            w.writerow([e["id"], e["cls"], f"{e['t']:.2f}", e["proto"],
                        int(e["bits"]), " ".join(e["args"])])


# --------------------------------------------------------------------------
# Running flows
# --------------------------------------------------------------------------

def error_text(stdout, stderr):
    try:
        err = json.loads(stdout).get("error")
    except (json.JSONDecodeError, TypeError, AttributeError):
        err = None
    return err or stderr.decode().strip() or "unknown error"


async def run_flow(entry, dest, ports, stats):
    waited = time.monotonic()
    port = await ports.get()
    stats["port_wait"] += time.monotonic() - waited
    stats["active"] += 1
    try:
        cmd = ["iperf3", "-c", dest, "-p", str(port), "-J"] + entry["args"]
        for attempt in range(3):
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode == 0:
                break
            msg = error_text(stdout, stderr)
            if "busy" in msg and attempt < 2:      # server still cleaning up
                await asyncio.sleep(0.5)
                continue
            break

        if proc.returncode == 0:
            name = f"flow_{entry['id']:03d}_{entry['cls']}.json"
            (OUTPUT / name).write_bytes(stdout)
            stats["done"] += 1
        else:
            stats["failed"] += 1
            print(f"Flow {entry['id']} ({entry['cls']}) failed: {msg}")
    finally:
        stats["active"] -= 1
        await asyncio.sleep(0.3)                    # let the server settle
        ports.put_nowait(port)


async def progress(start, stats, total):
    while True:
        await asyncio.sleep(10)
        print(f"t={time.monotonic() - start:5.0f}s  started {stats['started']}/{total}"
              f"  active {stats['active']}  done {stats['done']}"
              f"  failed {stats['failed']}", flush=True)


async def main(args):
    cfg = PROFILES[args.profile]
    rng = random.Random(args.seed)
    schedule = build_schedule(cfg, rng)
    summarise(args.profile, cfg, schedule, args.seed, args.port_count)
    if args.dry_run:
        return

    if shutil.which("iperf3") is None:
        sys.exit("iperf3 not found in PATH")

    OUTPUT.mkdir(exist_ok=True)
    write_schedule(schedule)

    ports = asyncio.Queue()
    for p in range(PORT_FIRST, PORT_FIRST + args.port_count):
        ports.put_nowait(p)

    stats = {"started": 0, "active": 0, "done": 0, "failed": 0, "port_wait": 0.0}
    start = time.monotonic()
    reporter = asyncio.create_task(progress(start, stats, len(schedule)))
    tasks = []
    for entry in schedule:
        delay = entry["t"] - (time.monotonic() - start)
        if delay > 0:
            await asyncio.sleep(delay)
        stats["started"] += 1
        tasks.append(asyncio.create_task(run_flow(entry, args.dest, ports, stats)))

    await asyncio.gather(*tasks)
    reporter.cancel()
    print(f"\nFinished in {time.monotonic() - start:.0f} s: {stats['done']} ok, "
          f"{stats['failed']} failed, total time spent waiting for a free port "
          f"{stats['port_wait']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Internet-like iperf3 traffic")
    ap.add_argument("profile", choices=sorted(PROFILES))
    ap.add_argument("--dest", default=DESTINATION)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--port-count", type=int, default=PORT_COUNT)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned load and exit without sending anything")
    try:
        asyncio.run(main(ap.parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
