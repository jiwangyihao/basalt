#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${WORK:?scratch directory}" "${DATA:?data root}"
g++ -std=c++20 -O3 -march=native -I../../include ../../src/models/deepseek41/kernels/engram_hash.cpp layout.cpp -o "$WORK/layout"
if [[ ! -e "$WORK/rows" ]]; then
 python3 -B inputs.py
 g++ -std=c++20 -O3 -march=native -I../../include ../../src/models/deepseek41/kernels/engram_hash.cpp capture.cpp -o "$WORK/capture"
 "$WORK/capture" > "$WORK/capture.csv"
fi
for c in 40 50; do
 "$WORK/layout" "$c" 335336 0 > "$WORK/equal$c"
 (for s in 1000000 10000000 50000000; do "$WORK/layout" "$c" "$s" 0; done) > "$WORK/py$c" &
 p=$!
 (for s in 50000 150000 335336; do "$WORK/layout" "$c" "$s" 1; done) > "$WORK/zh$c" &
 q=$!; wait "$p"; wait "$q"
done
echo 'train,hot,budget,py_tokens,zh_tokens,layout,test,cold_refs,unique_rows,unseen,unique_pages,gap_kib,bytes,ops,amp,io_s,fast_s,learn_s,layout_s,train_rows' > "$WORK/matrix.csv"
for f in "$WORK"/{py40,zh40,py50,zh50};do awk 1 "$f" >> "$WORK/matrix.csv";done
awk 'NR==1' "$WORK/matrix.csv" > "$WORK/equal.csv"
awk 1 "$WORK"/equal{40,50} >> "$WORK/equal.csv"
