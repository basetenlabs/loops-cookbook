"""Write a task file of cryptarithmetic problems: one level and a range of seeds.

The shipped task files came from these commands, run in this directory:

    python make_tasks.py 6 3000 2048 tasks.jsonl
    python make_tasks.py 6 10000 64 eval_tasks.jsonl
"""

import json
import sys

level, first_seed, count = (int(arg) for arg in sys.argv[1:4])
path = sys.argv[4]
with open(path, "w") as f:
    f.writelines(
        json.dumps({"id": f"L{level}-{seed}", "level": level, "seed": seed}) + "\n"
        for seed in range(first_seed, first_seed + count)
    )
print(f"wrote {count} tasks to {path}")
