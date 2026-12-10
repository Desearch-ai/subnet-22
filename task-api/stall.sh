#!/bin/zsh
# usage: stall.sh OUT "mode[:ips[:conc]]" ...
cd "$(dirname "$0")"
export CARGO_TARGET_DIR=/Users/mirian/Documents/desearch/subnet-22-stall/target-stall
out=$1; shift
for spec in "$@"; do
  parts=(${(s/:/)spec})
  free=$(memory_pressure | tail -1 | grep -o '[0-9]*')
  if (( free < 40 )); then echo "skip $spec: free memory $free%" >> $out; continue; fi
  STALL_MODE=$parts[1] STALL_IPS=${parts[2]:-6} STALL_CONC=${parts[3]:-64} \
    nice -n 5 cargo test -q --release --test api stall -- --ignored --nocapture 2>&1 \
    | grep -E "^== |^Before|^Attack|^After|^ +pings|^attacker|panicked|error" >> $out
done
echo "== done" >> $out
