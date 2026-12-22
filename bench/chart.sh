#!/bin/bash
# chart.sh: rewrites the progress chart in README.md (between the chart markers) from bench/throughput.tsv and
# bench/table.tsv: every attempt in order, GPU as bars, the same box's CPU as a line. GitHub draws it (Mermaid).
set -euo pipefail
cd "$(dirname "$0")/.."
rows=$( { tail -n +2 bench/throughput.tsv; [ -f bench/table.tsv ] && tail -n +2 bench/table.tsv; } | sort -t $'\t' -k1,1 \
  | awk -F'\t' '$11 != "" && $12 == "yes"')
n=$(wc -l <<<"$rows")
xs=$(seq -s, 1 "$n")
gpu=$(cut -f11 <<<"$rows" | paste -sd,)
cpu=$(cut -f10 <<<"$rows" | paste -sd,)
max=$(cut -f11 <<<"$rows" | sort -g | tail -1 | awk '{print int($1 * 1.15) + 1}')
block=$(cat <<MD
<!-- chart: made by bench/chart.sh -->
\`\`\`mermaid
xychart-beta
    title "Billion extended cells per second, attempt by attempt (bars: GPU, line: CPU)"
    x-axis "attempt" [$xs]
    y-axis "billion cells/s" 0 --> $max
    bar [$gpu]
    line [$cpu]
\`\`\`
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
