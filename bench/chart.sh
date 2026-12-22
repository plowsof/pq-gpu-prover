#!/bin/bash
# chart.sh: rewrites the progress chart in README.md (between the chart markers) from bench/throughput.tsv and
# bench/table.tsv: every attempt in order, GPU and the same box's CPU as lines, drawn to docs/attempts.png
# by bench/attempts-chart.py (matplotlib).
set -euo pipefail
cd "$(dirname "$0")/.."
n=$(python3 -I bench/attempts-chart.py docs/attempts.png)
block=$(cat <<'MD'
<!-- chart: made by bench/chart.sh -->
![BLAKE2s commit of one table, attempt by attempt: GPU against CPU](docs/attempts.png)
<!-- end chart -->
MD
)
python3 -I - "$block" <<'PY'
import sys
p = "README.md"
s = open(p).read()
block = sys.argv[1]
a, b = "<!-- chart: made by bench/chart.sh -->", "<!-- end chart -->"
if a in s:
    s = s[: s.index(a)] + block + s[s.index(b) + len(b):]
else:
    s = s.replace("### Against other GPU libraries", block + "\n\n### Against other GPU libraries", 1)
open(p, "w").write(s)
PY
echo "chart: $n attempts"
