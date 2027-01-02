set -eu
train=$1

# Forty little-endian uint16 token IDs, enough for different 33-token windows.
for n in 0 1 2 3 4 5 6 7 8 9; do
  printf '%s\000F\000o\000x\000' "$n"
done > tokens.u16

"$train" tokens.u16 -steps 1 -checkpoint first.fox > part.jsonl
"$train" tokens.u16 -steps 2 -resume first.fox -checkpoint last.fox >> part.jsonl
"$train" tokens.u16 -steps 2 -checkpoint full.fox > full.jsonl
test "$(wc -l < part.jsonl)" -eq 2
cmp part.jsonl full.jsonl
cmp last.fox full.fox
