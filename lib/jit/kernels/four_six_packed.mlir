    // Both signs of zero must encode as zero, matching the signed byte
    // output. Adding positive zero leaves every nonzero FP4 level intact.
    %plus_zero = arith.constant dense<0.0> : !tile
    %positive_zeros = arith.addf %selected, %plus_zero : !tile
    %adjacent = tt.reshape %positive_zeros : !tile -> tensor<128x8x2xf32>
    %x0, %x1 = tt.split %adjacent : tensor<128x8x2xf32> -> tensor<128x8xf32>
    // Encode neighboring columns and store four adjacent bytes at once.
    // Every selected value is already exactly representable in E2M1.
    %bytes = tt.elementwise_inline_asm "{ .reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a, $5, $1; cvt.rn.satfinite.e2m1x2.f32 b, $6, $2; cvt.rn.satfinite.e2m1x2.f32 c, $7, $3; cvt.rn.satfinite.e2m1x2.f32 d, $8, $4; mov.b32 $0, {a,b,c,d}; }" {constraints = "=r,f,f,f,f,f,f,f,f", packed_element = 4 : i32, pure = true} %x0, %x1 : tensor<128x8xf32>, tensor<128x8xf32> -> tensor<128x8xi8>
    %vp = tt.splat %values : !tt.ptr<i8> -> tensor<128x8x!tt.ptr<i8>>
    %vs = tt.addptr %vp, %offset : tensor<128x8x!tt.ptr<i8>>, !pairs
    tt.store %vs, %bytes : tensor<128x8x!tt.ptr<i8>>
