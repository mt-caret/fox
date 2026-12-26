set -eu

compiler=$1
include_dir=$(dirname "$2")

# Check each ascription independently, and require the generated type to be
# responsible so an unrelated compiler error cannot satisfy the test.
for name in output sharing axes scalar requirement dimensions fields features projection custom prefix rank; do
    signature=Wrong_$name
    echo "module Check : Mismatches.$signature = Mismatches" > check.ml
    if "$compiler" -color never -stop-after typing -I "$include_dir" check.ml > errors 2>&1; then
        echo "Unexpectedly accepted $signature" >&2
        exit 1
    fi
    if ! grep -q "Type declarations do not match" errors ||
       ! grep -Eq "type _fox_(shape_)?$name " errors; then
        cat errors >&2
        exit 1
    fi
done
