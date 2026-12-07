"""Splits the MiniF2F rows of the given problem ids into k jsonl files (same row format as the DS
file), so eval_generate can run on a subset without any change to it and save progress per shard.

    python make_shards.py --data minif2f.jsonl --ids zero_ids.txt --k 4 --prefix shards/zero
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--prefix", required=True)
    a = ap.parse_args()
    ids = set(open(a.ids).read().split())
    rows = [json.loads(x) for x in open(a.data) if x.strip()]
    rows = [r for r in rows if r["split"] == "test" and r["name"] in ids]
    assert len(rows) == len(ids), (len(rows), len(ids))
    for i in range(a.k):
        with open(f"{a.prefix}{i}.jsonl", "w") as f:
            for r in rows[i::a.k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows into", a.k, "shards")


if __name__ == "__main__":
    main()
