"""Shared bits for the command-line scripts."""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from steertransfer import config as C  # noqa: E402


def parser(desc):
    p = argparse.ArgumentParser(description=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", default=None, help="output root (default: $ST_OUT or ./outputs)")
    p.add_argument("--seed", type=int, default=C.SEED)
    return p
