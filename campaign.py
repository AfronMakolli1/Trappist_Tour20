"""Gentle search for a better submission, to run on your own machine for as long as you like.

Rounds of refine.py / lottery.py run one after another on a few CPU threads, at idle priority and, on Windows 11,
in efficiency mode (EcoQoS: power-efficient clocks), with a pause after each round. Every finished round is folded
into runs/pool.npz at once (written atomically, so stopping never damages the pool). When the time is up or on
Ctrl+C, submission.json and front.npz are rebuilt and verified by make_submission.py if the pool improved.

usage: python campaign.py [--minutes 60] [--threads N] [--rest 0.5]      (run.bat does the same on Windows)
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import hv
import refine

POOL, TMP, OUT, LOG = 'runs/pool.npz', 'runs/pool.tmp.npz', 'runs/round.npz', 'runs/campaign.log'
# mostly cheap warm-start rounds, a deeper one now and then; all take their bases by hypervolume leverage
ROUNDS = ['warm:0.5:lev', 'warm:1:lev', 'warm:2:lev', 'warm:4:lev', 'warm:2:lev:0-1000', 'suffix:1:lev',
          'scan:1:lev', 'suffix:2:lev', 'lottery']
LOW = subprocess.IDLE_PRIORITY_CLASS if os.name == 'nt' else 0


def eco(p):
    """Put process p in Windows 11 efficiency mode (EcoQoS): the OS runs it at power-efficient clocks."""
    if os.name == 'nt':
        import ctypes
        state = (ctypes.c_ulong * 3)(1, 1, 1)  # version 1, control and state mask PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(int(p._handle)), 4,  # 4: ProcessPowerThrottling
                                                     state, ctypes.sizeof(state))


def run(args, env, log=None):
    """One step as a low-priority, efficiency-mode child; returns its exit code. Ctrl+C kills it at once."""
    p = subprocess.Popen([sys.executable] + args, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=LOW)
    eco(p)
    try:
        while p.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        p.kill()
        raise
    return p.returncode


def fold():
    """Fold the round's tours into the pool (first nondominated layers, 3000 points); returns the pool's HV."""
    X, F = refine.pool([POOL, OUT])
    k = refine.compact(X, F, 3000)
    np.savez(TMP, x=X[k, :27], seq=X[k, 27:].astype(int), dv=F[k, 0], T=F[k, 1])
    os.replace(TMP, POOL)
    os.remove(OUT)
    return hv.hv(F[k])


def main():
    ap = argparse.ArgumentParser(description='Gentle search for a better submission; details in campaign.py.')
    ap.add_argument('--minutes', type=float, default=60.0,
                    help='how long to search; the round in progress still finishes (default 60)')
    ap.add_argument('--threads', type=int, default=max(1, os.cpu_count() // 4),
                    help='CPU threads to use, the main heat knob (default: a quarter of them, %(default)s here)')
    ap.add_argument('--rest', type=float, default=0.5,
                    help='pause after each round, as a fraction of its run time (default 0.5)')
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if os.name != 'nt':
        os.nice(19)  # the children inherit it
    env = dict(os.environ, NUMBA_NUM_THREADS=str(a.threads))
    seed, end = int(time.time()) % 10000, time.time() + 60 * a.minutes
    h0 = h = hv.hv(refine.pool([POOL])[1])
    print(f'pool HV {h0:,.0f}. Searching {a.minutes:g} min on {a.threads} threads, Ctrl+C stops early. '
          f'Details: {LOG}', flush=True)
    with open(LOG, 'a') as log:
        try:
            k = 0
            while time.time() < end:
                mode, t = ROUNDS[k % len(ROUNDS)], time.time()
                Path(OUT).unlink(missing_ok=True)
                if mode == 'lottery':
                    args = ['lottery.py', OUT, str(seed + k), '1', '1000', '1280', '1500', POOL]
                else:
                    args = ['refine.py', mode, OUT, str(seed + k), '150' if mode.startswith('warm') else '60', POOL]
                print(f'### {time.strftime("%Y-%m-%d %H:%M")} {" ".join(args)}', file=log, flush=True)
                code = run(args, env, log)
                if code == 0 and os.path.exists(OUT):
                    h = fold()
                print(f'{time.strftime("%H:%M")}  {mode:<18} {time.time() - t:5.0f} s   pool HV {h:,.0f} ({h - h0:+,.0f})'
                      + ('' if code == 0 else f'   failed, see {LOG}'), flush=True)
                time.sleep(max(0.0, min(a.rest * (time.time() - t), end - time.time())))
                k += 1
        except KeyboardInterrupt:
            print('stopped', flush=True)
    if h > h0:
        print('rebuilding and verifying submission.json with the ESA code (a few minutes, Ctrl+C skips it)...',
              flush=True)
        try:
            run(['make_submission.py', POOL], env)
        except KeyboardInterrupt:
            print(f'skipped; to rebuild it later: python make_submission.py {POOL}')
    else:
        print('no improvement this time; submission.json is unchanged')


if __name__ == '__main__':
    main()
