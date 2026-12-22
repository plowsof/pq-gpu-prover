#!/bin/bash
# try-table.sh "what changed" [kept: yes|no] [log_rows log_blowup]: like try.sh, for examples/table: the block
# circuit's BLAKE2s table from its compression inputs to the Merkle root, the CPU building the table and committing
# as the prover does, the GPU getting only the inputs. Appends a row to bench/table.tsv (same columns as
# throughput.tsv; width is 1968).
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:?say what changed}; kept=${2:-no}; rows=${3:-20}; blowup=${4:-1}
read -r host port <<<"$(echo "${PQGPU_BOX:?set PQGPU_BOX}" | sed 's/ -p / /')"
ctl=/tmp/claude-1000/s/pqgpu-ssh-%r@%h:%p
ssh_opts=(-i ~/.ssh/id_ed25519_vast -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath="$ctl" -o ControlPersist=30m -p "$port")
rsync -rlt --delete --exclude target --exclude .git -e "ssh ${ssh_opts[*]}" ./ "$host:/root/pq-gpu-prover/"
out=$(ssh "${ssh_opts[@]}" "$host" "cd /root/pq-gpu-prover && . /root/.cargo/env && export PATH=/usr/local/cuda/bin:\$PATH CUDA_ARCH=${PQGPU_ARCH:-89} RAYON_NUM_THREADS=\${PQGPU_THREADS:-\$(nproc)} \
  && cargo build -q --release --features cuda --example table 2>&1 | grep -E '^error' -A5 | head -20; \
  ./target/release/examples/table $rows $blowup 3 2>&1; \
  echo \"gpu model: \$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\"; echo \"cpu model: \$(lscpu | sed -n 's/^Model name: *//p' | head -1)\"")
cpu=$(sed -n 's/^cpu from inputs: best .*, \([0-9.]*\) billion.*/\1/p' <<<"$out")
gpu=$(sed -n 's/^pq-gpu-prover from inputs: best .*, \([0-9.]*\) billion.*/\1/p' <<<"$out")
eq=$(grep -q '^roots equal' <<<"$out" && grep -q '^table built on the card equals' <<<"$out" && echo yes || echo no)
commit=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- gpu vendor blake2s-hash || echo +dirty)
[ -f bench/table.tsv ] || head -1 bench/throughput.tsv >bench/table.tsv
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$commit" "$what" "$kept" \
  "$(sed -n 's/^gpu model: //p' <<<"$out")" "$(sed -n 's/^cpu model: //p' <<<"$out")" "$rows" 1968 "$((1 << blowup))" \
  "${cpu:-}" "${gpu:-}" "$eq" "from inputs" >>bench/table.tsv
[ -n "$gpu" ] || echo "$out" | tail -20
echo "$what: from inputs, GPU ${gpu:-failed} vs CPU ${cpu:-?} billion cells/s, table and roots equal: $eq"
