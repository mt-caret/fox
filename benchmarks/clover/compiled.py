"""Count projection calls in a reference-size Clover training scan."""

import argparse
import csv
import re
import sys
from pathlib import Path


def only(directory, pattern):
    (path,) = directory.glob(f"*pmap_scan*{pattern}")
    return path.read_text()


def count(directory):
    before = only(directory, "before_optimizations.txt")
    after = only(directory, "after_optimizations.txt")
    memory = only(directory, "after_optimizations-memory-usage-report.txt")
    spaces = dict(re.findall(r"Memory Space: (\w+) .*\nTotal bytes: (\d+)", memory))
    requested = before.count('custom_call_target="__op$block_scaled_dot"')
    scaled = after.count('custom_call_target="__cudnn$blockScaledDot"')
    gemms = re.findall(
        r'= \(\w+\[(\d+),(\d+)\].* custom-call\(.*custom_call_target="__cublas\$lt\$matmul"',
        after,
    )
    rotations = sum(cols == "128" for _, cols in gemms)
    kv = gemms.count(("32768", "896"))
    if after.count(
        'custom_call_target="__cudnn$fmhaPackedSoftmax"'
    ) != 29 or requested not in (0, 522):
        raise ValueError(f"Unexpected model or compiler in {directory}")
    if requested != scaled + kv:
        raise ValueError("Some block-scaled products are unaccounted for")
    return {
        "precision": "Quartet" if requested else "Bfloat16",
        "requested_block_products": requested,
        "cudnn_block_products": scaled,
        "cublas_key_value_forward": kv,
        "cublas_hadamard": rotations,
        "cublas_total": len(gemms),
        "fusions": after.count(" fusion("),
        "default_bytes": int(spaces["default"]),
        "collective_bytes": int(spaces["color_7"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", type=Path, nargs="+")
    rows = [count(path) for path in parser.parse_args().dumps]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
