    // Ordered comparisons in Fox map NaN to zero. Hardware maps it to
    // positive six. Keep the original operand for all arithmetic.
    %ordered = arith.cmpf ord, %unit, %unit : !tile
    %fp4zero = arith.constant dense<0.0> : !tile
    %fp4_valid = arith.select %ordered, %unit, %fp4zero : !mask, !tile

    // Convert adjacent values to E2M1 with finite saturation, RNE.
    // Hardware takes odd first so the even column occupies the low nibble.
    %pairs = tt.reshape %fp4_valid : !tile -> tensor<$BLOCKSx8x2xf32>
    %even, %odd = tt.split %pairs : tensor<$BLOCKSx8x2xf32> -> !value
    // Widen here so the FP32 inner product below keeps the same scalar
    // FMA chain as software. Separate half casts can trigger packed multiplies.
    %raw_out, %f_l, %f_r = tt.elementwise_inline_asm "{ .reg .b8 v; .reg .b32 pair; .reg .b16 even, odd; cvt.rn.satfinite.e2m1x2.f32 v, $4, $3; mov.b32 $0, {v,0,0,0}; cvt.rn.f16x2.e2m1x2 pair, v; mov.b32 {even,odd}, pair; cvt.f32.f16 $1, even; cvt.f32.f16 $2, odd; }" {constraints = "=r,=f,=f,f,f", packed_element = 1 : i32, pure = true} %even, %odd : !value, !value -> !pos, !value, !value
    // Fox stores canonical positive zero. A magnitude plus 7 sets bit
    // three if nonzero, independently in each nibble, with no carry.
    %seven = arith.constant dense<119> : !pos
    %nmag = arith.andi %raw_out, %seven : !pos
    %nonzero = arith.addi %nmag, %seven : !pos
    %sign_mask = arith.ori %nonzero, %seven : !pos
    %clean = arith.andi %raw_out, %sign_mask : !pos
    %bytes = arith.trunci %clean : !pos to tensor<$BLOCKSx8xi8>

    // Unpacking through half is exact for every E2M1 value. Keep EDEN's
    // correction in Float32 and preserve the original even/odd order.
    %f_both = tt.join %f_l, %f_r : !value -> tensor<$BLOCKSx8x2xf32>
    %rounded = tt.reshape %f_both : tensor<$BLOCKSx8x2xf32> -> !tile
