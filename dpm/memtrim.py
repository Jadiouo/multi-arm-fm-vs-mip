"""Give freed heap memory back to the OS (glibc only).

glibc keeps freed arenas (the E x N MjData of a rollout, the 1024 x 1024 x F temporaries of the MMD) and a long-lived worker
process then grows monotonically over groups.  malloc_trim(0) returns the free pages; it changes no value, no random state and
no summation order.  On a non-glibc libc or on any failure it is a no-op and never raises.  Set DPM_MEMLOG=1 to print the RSS
after each call to stderr (never into a result row).
"""
import ctypes, os, sys

_libc = None
_tried = False


def _get():
    global _libc, _tried
    if not _tried:
        _tried = True
        try:
            lib = ctypes.CDLL("libc.so.6")
            lib.malloc_trim                      # AttributeError on a libc without it
            _libc = lib
        except Exception:
            _libc = None
    return _libc


def _rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        pass
    return float("nan")


def trim(label=""):
    """malloc_trim(0) when available; returns True if it ran. Never raises."""
    ok = False
    try:
        lib = _get()
        if lib is not None:
            lib.malloc_trim(0)
            ok = True
    except Exception:
        ok = False
    try:
        if os.environ.get("DPM_MEMLOG"):
            print(f"[memtrim] pid={os.getpid()} {label} rss={_rss_mb():.0f}MiB trim={ok}", file=sys.stderr, flush=True)
    except Exception:
        pass
    return ok
