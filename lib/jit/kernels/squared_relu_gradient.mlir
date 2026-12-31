    // Apply the squared ReLU pullback to the incoming BF16 tile. Round its
    // cotangent before both the Float32 bias reduction and the FP8 products.
    %pg = tt.addptr %pre, %start : !tt.ptr<bf16>, i64
    %pb = tt.splat %pg : !tt.ptr<bf16> -> !source_ptrs
    %pp = tt.addptr %pb, %index : !source_ptrs, !indices
    %raw = tt.load %pp : !source_ptrs
    %p = arith.extf %raw : !bf16_tile to !tile
    %incoming = arith.extf %input : !bf16_tile to !tile
    %zero = arith.constant dense<0.0> : !tile
    %positive = arith.cmpf ogt, %p, %zero : !tile
    // A saturated contraction passes +0 to the multiply, even for a nonfinite
    // incoming gradient. Do not move the select past the multiply (inf * 0).
    %bound = arith.constant dense<$BOUNDED> : !mask
    %cutoff = arith.constant dense<$FIRST_SATURATED> : !tile
    %saturated = arith.cmpf oge, %p, %cutoff : !tile
    %stop = arith.andi %bound, %saturated : !mask
    %dy = arith.select %stop, %zero, %incoming : !mask, !tile
    // The pullback adds two BF16 products. Preserve the rounding before
    // doubling as well, including at the BF16 subnormal boundary.
    %product = arith.mulf %p, %dy : !tile
    %bf_product = arith.truncf %product : !tile to !bf16_tile
    %term = arith.extf %bf_product : !bf16_tile to !tile
    %twice = arith.addf %term, %term : !tile
    %gated = arith.select %positive, %twice, %zero : !mask, !tile
    %rounded = arith.truncf %gated : !tile to !bf16_tile
    %x = arith.extf %rounded : !bf16_tile to !tile
