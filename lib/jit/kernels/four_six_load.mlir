    %stride = arith.constant dense<16> : !rows
    %row = arith.muli %rows, %stride : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<128x1xi32>
    %rt = tt.broadcast %r : tensor<128x1xi32> -> !pos
    %dc = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %c = tt.expand_dims %dc {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %ct = tt.broadcast %c : tensor<1x16xi32> -> !pos
    %offset = arith.addi %rt, %ct : !pos
    %xp = tt.splat %x : !tt.ptr<bf16> -> tensor<128x16x!tt.ptr<bf16>>
    %xs = tt.addptr %xp, %offset : tensor<128x16x!tt.ptr<bf16>>, !pos
    %loaded = tt.load %xs : tensor<128x16x!tt.ptr<bf16>>
