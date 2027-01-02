  tt.func public @eden(
      %x: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %values: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %corrected: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %tile = tt.get_program_id x : i32
    %height = arith.constant 128 : i32
    %start = arith.muli %tile, %height : i32
    %base = tt.splat %start : i32 -> !rows
    %dr = tt.make_range {start = 0 : i32, end = 128 : i32} : !rows
    %rows = arith.addi %base, %dr : !rows
    %stride = arith.constant dense<8> : !rows
    %row = arith.muli %rows, %stride : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<128x1xi32>
    %rt = tt.broadcast %r : tensor<128x1xi32> -> !pos
    %dc = tt.make_range {start = 0 : i32, end = 8 : i32} : !cols
    %c = tt.expand_dims %dc {axis = 0 : i32} : !cols -> tensor<1x8xi32>
    %ct = tt.broadcast %c : tensor<1x8xi32> -> !pos
    %offset = arith.addi %rt, %ct : !pos
    // The input is 16-byte aligned. Split each adjacent Float32 pair
    // in registers, preserving the original 16-column reduction order.
    %x64 = tt.bitcast %x : !tt.ptr<f32> -> !tt.ptr<i64>
    %xp = tt.splat %x64 : !tt.ptr<i64> -> !in
    %xs = tt.addptr %xp, %offset : !in, !pos
    %words = tt.load %xs : !in
    %shift = arith.constant dense<32> : !words
    %upper = arith.shrui %words, %shift : !words
    %even_bits = arith.trunci %words : !words to !pos
    %odd_bits = arith.trunci %upper : !words to !pos
    %left = tt.bitcast %even_bits : !pos -> !value
    %right = tt.bitcast %odd_bits : !pos -> !value
    %pair = tt.join %left, %right : !value -> tensor<128x8x2xf32>
    %input = tt.reshape %pair : tensor<128x8x2xf32> -> !tile
