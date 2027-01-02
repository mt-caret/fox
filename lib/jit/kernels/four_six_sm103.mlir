    // Ordered comparisons in Fox map NaN to zero. Hardware maps it to
    // positive six. Keep the original operand for all arithmetic.
    %ordered = arith.cmpf ord, %unit, %unit : !candidates
    %fp4zero = arith.constant dense<0.0> : !candidates
    %fp4_valid = arith.select %ordered, %unit, %fp4zero : tensor<128x16x2xi1>, !candidates

    // Quantize both 6/4 candidates by pairing their innermost dimension.
    %even, %odd_hw = tt.split %fp4_valid : !candidates -> !tile
    %decoded = tt.elementwise_inline_asm "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; cvt.rn.f16x2.e2m1x2 $0, v; }" {constraints = "=r,f,f", packed_element = 1 : i32, pure = true} %even, %odd_hw : !tile, !tile -> !pos
    %half_shift = arith.constant dense<16> : !pos
    %upper_bits = arith.shrui %decoded, %half_shift : !pos
    %bare_l = arith.trunci %decoded : !pos to tensor<128x16xi16>
    %bare_r = arith.trunci %upper_bits : !pos to tensor<128x16xi16>
    %half_l = tt.bitcast %bare_l : tensor<128x16xi16> -> tensor<128x16xf16>
    %half_r = tt.bitcast %bare_r : tensor<128x16xi16> -> tensor<128x16xf16>
    %f_l = arith.extf %half_l : tensor<128x16xf16> to !tile
    %f_r = arith.extf %half_r : tensor<128x16xf16> to !tile
    %rounded = tt.join %f_l, %f_r : !tile -> !candidates
