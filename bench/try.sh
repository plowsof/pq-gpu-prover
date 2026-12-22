#!/bin/bash
# try.sh "what changed" [kept: yes|no] [log_rows width log_blowup]: one fix-try-read pass on the GPU box.
# Sends this working tree (not target/) to the box, rebuilds there, runs examples/throughput, prints one line and
# appends a row to bench/throughput.tsv. The box: PQGPU_BOX="root@host -p port" (ssh key ~/.ssh/id_ed25519_vast).
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:?say what changed}; kept=${2:-no}; rows=${3:-20}; width=${4:-1968}; blowup=${5:-1}
read -r host port <<<"$(echo "${PQGPU_BOX:?set PQGPU_BOX}" | sed 's/ -p / /')"
ctl=/tmp/claude-1000/s/pqgpu-ssh-%r@%h:%p
ssh_opts=(-i ~/.ssh/id_ed25519_vast -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath="$ctl" -o ControlPersist=30m -p "$port")
rsync -rlt --delete --exclude target --exclude .git -e "ssh ${ssh_opts[*]}" ./ "$host:/root/pq-gpu-prover/"
out=$(ssh "${ssh_opts[@]}" "$host" "cd /root/pq-gpu-prover && . /root/.cargo/env && export PATH=/usr/local/cuda/bin:\$PATH CUDA_ARCH=${PQGPU_ARCH:-89} RAYON_NUM_THREADS=\${PQGPU_THREADS:-\$(nproc)} \
  && cargo build -q --release --features cuda --example throughput 2>&1 | grep -E '^error' -A5 | head -20; \
  ./target/release/examples/throughput $rows $width $blowup 3 2>&1; \
  echo \"gpu model: \$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\"; echo \"cpu model: \$(lscpu | sed -n 's/^Model name: *//p' | head -1)\"")
cpu=$(sed -n 's/^cpu: best .*, \([0-9.]*\) billion.*/\1/p' <<<"$out")
gpu=$(sed -n 's/^pq-gpu-prover resident: best .*, \([0-9.]*\) billion.*/\1/p' <<<"$out")
gpu_copy=$(sed -n 's/^pq-gpu-prover: best .*, \([0-9.]*\) billion.*/\1/p' <<<"$out")
eq=$(grep -q '^roots equal' <<<"$out" && echo yes || echo no)
commit=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- gpu vendor blake2s-hash || echo +dirty)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$commit" "$what" "$kept" \
  "$(sed -n 's/^gpu model: //p' <<<"$out")" "$(sed -n 's/^cpu model: //p' <<<"$out")" "$rows" "$width" "$((1 << blowup))" \
  "${cpu:-}" "${gpu:-}" "$eq" "copied-back path ${gpu_copy:-?}" >>bench/throughput.tsv
if [ -z "$gpu" ]; then echo "$out" | tail -20; else grep "per run" <<<"$out" || true; fi
echo "$what: GPU kept on card ${gpu:-failed}, copied back ${gpu_copy:-?}, CPU ${cpu:-?} billion cells/s, roots equal: $eq"
