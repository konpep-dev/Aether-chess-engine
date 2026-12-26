# make_search_labels.py
# Usage: python make_search_labels.py [games] [maxPlies] [depth]
# Runs self-play games with the current AetherNet engine, labels each
# collected position with a depth-N search score, and writes
# data/search_labeled.csv for the next training round.
#
# WARNING: train_nn.cpp currently reads classical targets (evaluateClassical).
# To use these labels you must modify train_nn.cpp to read this CSV instead.

import subprocess
import sys
import os
import csv

def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    plies = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    print(f"[Aether] Running {games} self-play games for label generation...")
    r = subprocess.run([".\\selfplay.exe", str(games), str(plies), "100"],
                       capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print("selfplay failed:", r.stderr)
        return 1

    if not os.path.exists("data/selfplay.csv"):
        print("No data/selfplay.csv found.")
        return 1

    with open("data/selfplay.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Collected {len(rows)} positions. Labeling with search depth {depth}...")

    labeled = []
    for i, row in enumerate(rows):
        fen = row["fen"].strip('"')

        cmd = f"position fen {fen}\ngo depth {depth}\nquit\n"
        p = subprocess.run([".\\aether.exe"], input=cmd, capture_output=True, text=True)
        out = p.stdout

        score_cp = None
        for line in out.splitlines():
            if "score cp" in line:
                parts = line.split()
                try:
                    idx = parts.index("cp")
                    score_cp = int(parts[idx + 1])
                except Exception:
                    pass
                break

        if score_cp is None:
            score_cp = int(row["classical_cp"])  # fallback

        labeled.append({
            "fen": fen,
            "side": row["side_to_move"],
            "label_cp": score_cp,
            "source": "search_depth_" + str(depth)
        })

        if (i + 1) % 50 == 0:
            print(f"  labeled {i + 1}/{len(rows)}")

    os.makedirs("data", exist_ok=True)
    with open("data/search_labeled.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fen", "side", "label_cp", "source"])
        w.writeheader()
        w.writerows(labeled)

    print(f"Wrote data/search_labeled.csv with {len(labeled)} positions.")
    print("Next: modify train_nn.cpp to read this CSV as training targets, then retrain.")

if __name__ == "__main__":
    main()