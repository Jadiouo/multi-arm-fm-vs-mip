#!/usr/bin/env python3
"""Check docs/canonical_numbers.md against the result files it cites (standard library only).

Replaces ml-deliver's make_tables.py --check: this project's experiments.tsv has a different format.

For every table row whose first cell looks like an id (N1, N2, ...):
  * column `校驗鍵` = `FILE::loc;loc;...` (backticks optional).
      loc = a/b/0/c            path into a json file (ints index lists)
          = md(SEC~FIRST~COL)  in a markdown file: the section whose heading line starts with SEC,
                               first table row whose first cell == FIRST, cell number COL (0-based)
          = re(SEC~REGEX)      in a markdown section: group 1 of the first regex match
  * values from the locs are flattened in order and compared with the tokens in column `數字`:
      numbers   -> |value - written| <= half a unit of the written last decimal place
      True/False-> must match the bool token
      strings   -> must occur in the cell text
    The number of numeric/bool tokens in the cell must equal the number of numeric/bool values.
  * column `結果檔`: each comma-separated name (globs allowed) must exist in results/s1/ ; *.jsonl names must
    appear in docs/experiments.tsv.
  * column `commit`: every hex token (7+ chars) must be a commit in this repo (skipped if git is unavailable,
    or if the repo lacks the tag `narm-frozen`, i.e. in the public release without the development history).
Exit 1 if any row mismatches, or if 0 rows were found.
"""
import argparse
import csv
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?|(?<!\w)(?:True|False)(?!\w)")
ID = re.compile(r"^[A-Z]+\d+$")


def split_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def parse_table(md_path):
    header, rows = None, []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = split_row(line)
        if header is None:
            if "編號" in cells and "校驗鍵" in cells:
                header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if ID.match(cells[0]) and len(cells) == len(header):
            # column names may carry a parenthesised note; key by the leading word
            rows.append({k.split("（")[0].strip(): v for k, v in zip(header, cells)})
    return rows


def section_lines(md_text, sec):
    lines = md_text.splitlines()
    out, on = [], False
    for ln in lines:
        if ln.startswith("#"):
            if on:
                break
            if ln.startswith(sec):
                on = True
            continue
        if on:
            out.append(ln)
    if not on:
        raise KeyError(f"section {sec!r} not found")
    return out


def get_json(obj, path):
    for part in path.split("/"):
        if isinstance(obj, list):
            obj = obj[int(part)]
        else:
            obj = obj[part]
    return obj


def flatten(v):
    if isinstance(v, list):
        for x in v:
            yield from flatten(x)
    else:
        yield v


def resolve(fpath, loc):
    """return list of values for one loc"""
    if fpath.suffix == ".json" and not loc.startswith(("md(", "re(")):
        return list(flatten(get_json(json.loads(fpath.read_text(encoding="utf-8")), loc)))
    text = fpath.read_text(encoding="utf-8")
    m = re.fullmatch(r"(md|re)\((.*)\)", loc)
    if not m:
        raise ValueError(f"bad loc {loc!r}")
    kind, body = m.groups()
    if kind == "md":
        sec, first, col = body.split("~")
        for ln in section_lines(text, sec):
            if ln.startswith("|"):
                cells = split_row(ln)
                if cells[0] == first:
                    return [float(cells[int(col)])]
        raise KeyError(f"row {first!r} not found in {sec!r}")
    sec, rx = body.split("~", 1)
    mm = re.search(rx, "\n".join(section_lines(text, sec)))
    if not mm:
        raise KeyError(f"regex {rx!r} no match in {sec!r}")
    return [float(mm.group(1))]


def check_row(row, root):
    errs = []
    cell = row["數字"]
    key = row["校驗鍵"].replace("`", "").strip()
    if "::" not in key:
        return ["校驗鍵 missing FILE::loc"]
    fname, locs = key.split("::", 1)
    fpath = root / fname
    if not fpath.exists():
        return [f"file not found: {fname}"]
    values = []
    try:
        for loc in locs.split(";"):
            values += resolve(fpath, loc.strip())
    except Exception as e:  # noqa: BLE001
        return [f"cannot resolve key: {type(e).__name__}: {e}"]
    tokens = TOKEN.findall(cell)
    ti = 0
    for v in values:
        if isinstance(v, str):
            if v not in cell:
                errs.append(f"string {v!r} not in cell")
            continue
        if ti >= len(tokens):
            errs.append("fewer tokens in cell than values in json")
            break
        tok = tokens[ti]
        ti += 1
        if isinstance(v, bool) or tok in ("True", "False"):
            if not (isinstance(v, bool) and tok == str(v)):
                errs.append(f"bool mismatch: json {v!r} vs written {tok}")
            continue
        if v is None:
            errs.append(f"json value is null vs written {tok}")
            continue
        dec = len(tok.split(".")[1]) if "." in tok else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if abs(float(v) - float(tok)) > tol:
            errs.append(f"json {v!r} vs written {tok} (tol {tol:.4g})")
    if ti < len(tokens):
        errs.append(f"{len(tokens) - ti} extra numeric token(s) in cell: {tokens[ti:]}")
    return errs


def tsv_files(root):
    p = root / "docs" / "experiments.tsv"
    if not p.exists():
        return set()
    with p.open(encoding="utf-8") as f:
        return {r["results_file"] for r in csv.DictReader(f, delimiter="\t")}


def git_has(root, sha):
    try:
        r = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=root, capture_output=True)
    except OSError:
        return True
    if r.returncode == 128 and b"not a git" in r.stderr.lower():
        return True
    if r.returncode != 0 and not has_dev_history(root):
        return True
    return r.returncode == 0


def has_dev_history(root):
    """True in the development repository (it carries the tag narm-frozen); the public release has one commit."""
    r = subprocess.run(["git", "rev-parse", "-q", "--verify", "refs/tags/narm-frozen"], cwd=root, capture_output=True)
    return r.returncode == 0


def check_meta(row, root, tsv):
    errs = []
    for name in re.split(r"[,\s]+", row["結果檔"].replace("`", "").strip()):
        if not name:
            continue
        hits = glob.glob(str(root / "results" / "s1" / name))
        if not hits:
            errs.append(f"results file not found: {name}")
        elif name.endswith(".jsonl"):
            for h in hits:
                if Path(h).name not in tsv:
                    errs.append(f"{Path(h).name} not in experiments.tsv")
    for sha in re.findall(r"\b[0-9a-f]{7,40}\b", row["commit"]):
        if not git_has(root, sha):
            errs.append(f"commit not found: {sha}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/canonical_numbers.md")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    rows = parse_table(root / a.md)
    if not rows:
        print("FAIL: 0 canonical rows found")
        return 1
    tsv = tsv_files(root)
    bad = 0
    for r in rows:
        errs = check_row(r, root) + check_meta(r, root, tsv)
        if errs:
            bad += 1
            print(f"FAIL {r['編號']} [{r['數字']}]: " + "; ".join(errs))
    print(f"{len(rows)} rows checked, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
