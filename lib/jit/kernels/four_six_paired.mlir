    // The packed result has eight bytes per block. Read the same eight
    // positions as pairs of Bfloat16 inputs to keep the sixteen columns in
    // a single lane, in order, for the error comparison.
    %stride = arith.constant dense<8> : !rows
    %row = arith.muli %rows, %stride : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<128x1xi32>
    %rt = tt.broadcast %r : tensor<128x1xi32> -> !pairs
    %dc = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c = tt.expand_dims %dc {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %ct = tt.broadcast %c : tensor<1x8xi32> -> !pairs
    %offset = arith.addi %rt, %ct : !pairs
    %x32 = tt.bitcast %x : !tt.ptr<bf16> -> !tt.ptr<i32>
    %xp = tt.splat %x32 : !tt.ptr<i32> -> tensor<128x8x!tt.ptr<i32>>
    %xs = tt.addptr %xp, %offset : tensor<128x8x!tt.ptr<i32>>, !pairs
    %words = tt.load %xs : tensor<128x8x!tt.ptr<i32>>
    %sh16 = arith.constant dense<16> : !pairs
    %high16 = arith.shrui %words, %sh16 : !pairs
    %lo_i = arith.trunci %words : !pairs to tensor<128x8xi16>
    %hi_i = arith.trunci %high16 : !pairs to tensor<128x8xi16>
    %lo_b = tt.bitcast %lo_i : tensor<128x8xi16> -> tensor<128x8xbf16>
    %hi_b = tt.bitcast %hi_i : tensor<128x8xi16> -> tensor<128x8xbf16>
    %packed_b = tt.join %lo_b, %hi_b : tensor<128x8xbf16> -> tensor<128x8x2xbf16>
    %loaded = tt.reshape %packed_b : tensor<128x8x2xbf16> -> tensor<128x16xbf16>
