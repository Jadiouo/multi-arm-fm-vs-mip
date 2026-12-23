"""Independent oracle for the diag34 judgement rules (docs/ANALYSIS_PLAN_diag34.md s5).

Written from the PLAN TEXT, not from scripts/analyze_diag34.py: this module imports nothing from the analysis.  `expected(R)` returns the multiset of rule ids
the plan requires for a world R = {arm: record}; the test compares it with `analyze_diag34.evaluate`.  A record needs only the keys
run, void4, void6, n5, n2, zP (primary zone), zF, zM (end zones, '0','1+','2+','1-','2-' or None for C arms) and family.
Edit this file only together with the plan table, and in the same direction (a rule changed in one place only is exactly what this oracle exists to catch)."""
import collections

ZONES = ("2+", "1+", "0", "1-", "2-")
ARMS = ("A1", "R1", "C34", "W34", "S34", "W12", "S12", "C12", "WS34", "ALL34")
SINGLES = ("A1", "W34", "S34", "C34")


def up(z, level=1):
    return z in (("1+", "2+") if level == 1 else ("2+",))


def dn(z, level=1):
    return z in (("1-", "2-") if level == 1 else ("2-",))


def state(r):
    """plan s4.3: not run = NR, void (N4/N6) = VOID, no conclusion (N2/N5) = NC, else the primary zone"""
    if not r["run"]:
        return "NR"
    if r["void4"] or r["void6"]:
        return "VOID"
    if r["n5"] or r["n2"]:
        return "NC"
    return r["zP"]


def expected(R):
    e = collections.Counter()
    st = {a: state(R[a]) for a in ARMS}
    # ---- N (s5 N table)
    for a in ARMS:
        r = R[a]
        if not r["run"]:
            e["N7"] += 1
            continue
        if r["void4"]:
            e["N4"] += 1
        if r["void6"]:
            e["N6"] += 1
        if r["void4"] or r["void6"]:
            continue
        if r["n5"]:
            e["N5"] += 1
        elif r["n2"]:
            e["N2"] += 1
        if r["zP"] == "0" and not r["n5"]:          # N1: executed, not void, N5 not triggered (N2 keeps its N1)
            e["N1"] += 1
    # ---- J
    a, b = st["A1"], st["R1"]
    if a not in ZONES or b not in ZONES:
        e["J7"] += 1
    else:
        if a == "2+" and b == "2-":
            e["J1"] += 1
        elif a == "2+":
            e["J2"] += 1
        elif b == "2-":
            e["J3"] += 1
        if a == "0" and b == "0":
            e["J4"] += 1
        if not (a == "2+" or b == "2-") and (a in ("1+", "1-") or b in ("1+", "1-")):
            e["J5"] += 1
        if dn(a) or up(b):
            e["J6"] += 1
    # ---- K (W34/S34 with their D=12 control)
    for X, C in (("W34", "W12"), ("S34", "S12")):
        s = st[X]
        if s == "2+":
            c = R[C]
            if st[C] not in ZONES:
                e["K10"] += 1
            else:
                rising = up(c["zF"]) or dn(c["zM"])           # 'direction that raises the difference'
                falling = dn(c["zF"]) or up(c["zM"])
                if rising and falling:
                    e["K9"] += 1
                elif rising:
                    e["K2"] += 1
                elif falling:
                    e["K8"] += 1
                else:
                    e["K1"] += 1                               # both ends Z0
        elif s == "1+":
            e["K7"] += 1
        elif dn(s):
            e["K5"] += 1
        if s in ZONES:
            e["K6"] += 1
    for C in ("W12", "S12", "C12"):
        if st[C] in ZONES:
            e["K12"] += 1
    w, s_, ws = st["W34"], st["S34"], st["WS34"]
    if w == "0" and s_ == "0" and ws in ("NR", "0"):
        e["K3"] += 1
    if ws == "2+":
        e["K4" if (w != "2+" and s_ != "2+") else "K11"] += 1
    elif ws == "1+":
        e["K7"] += 1
    elif dn(ws):
        e["K5"] += 1
    if ws in ZONES:
        e["K6"] += 1
    # ---- C
    c = st["C34"]
    if c == "2+":
        e["C1"] += 1
    elif c == "1+":
        e["C4"] += 1
    elif c == "0":
        e["C2"] += 1
    elif dn(c):
        e["C3"] += 1
    # ---- M (non-C arms with an informative state and primary or an end at Z>=1)
    for a_ in ARMS:
        r = R[a_]
        if st[a_] not in ZONES or r["family"] == "C":
            continue
        zf, zm, zp = r["zF"], r["zM"], r["zP"]
        if zp == "0" and zf == "0" and zm == "0":
            continue
        if zf != "0" and zm != "0":
            m = "M3" if zf[1] == zm[1] else "M4"
        elif zp == "0":                                        # primary Z0, exactly one end at Z>=1
            m = "M7"
        elif zf != "0":
            m = "M1"
        elif zm != "0":
            m = "M2"
        else:
            m = "M0"
        e[m] += 1
        if a_ in ("A1", "R1") and zm in ("2+", "2-") and m in ("M2", "M3"):
            e["M5"] += 1
    if st["ALL34"] in ZONES:
        e["M6"] += 1
    # ---- X
    ups = [x for x in SINGLES if st[x] == "2+"]
    al = st["ALL34"]
    if len(ups) >= 2:
        e["X3"] += 1
    elif len(ups) == 1:
        e["X4"] += 1
    else:
        all_info = all(st[x] in ZONES for x in SINGLES)
        if al == "2+" and all_info:
            e["X2"] += 1
        elif all_info and al in ("0", "1-", "2-"):
            e["X1"] += 1
        elif all_info and al == "1+":
            e["X7"] += 1
        else:
            e["X9"] += 1                                       # incl. ALL34 Z2 up while some single arm is not informative
        for g in ("1+", "1-"):
            if sum(st[x] == g for x in SINGLES) >= 2:
                e["X6"] += 1
    if al == "2+":
        e["X5"] += 1
    return e


EXCLUSIVE = (("J1", "J2", "J3", "J7"), ("J4", "J7"), ("X1", "X2", "X3", "X4", "X7", "X9"))
