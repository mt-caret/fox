  tt.func public @rotate_eden(
$INPUTS
      %matrix: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %values: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %corrected: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    // Each program produces 64 rows of 128 transformed values. Only
    // the source addressing depends on the orientation of the operand.
    %tile_x = tt.get_program_id x : i32
    %tile_y = tt.get_program_id y : i32
    %tiles_x = tt.get_num_programs x : i32
    %tiles_y = tt.get_num_programs y : i32
    %n64 = arith.constant 64 : i32
    %n128 = arith.constant 128 : i32
    %first_col = arith.muli %tile_x, %n128 : i32
    %first_row = arith.muli %tile_y, %n64 : i32
    %indices = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
$SOURCE
    // Keep the original dense BF16 product and Float32 accumulator.
    // Split its rows into contiguous EDEN blocks before any rounding.
    %ri = tt.expand_dims %indices {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %ci = tt.expand_dims %indices {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %mr = tt.broadcast %ri : tensor<128x1xi32> -> tensor<128x128xi32>
    %mc = tt.broadcast %ci : tensor<1x128xi32> -> tensor<128x128xi32>
    %width = arith.constant dense<128> : tensor<128x128xi32>
    %start = arith.muli %mr, %width : tensor<128x128xi32>
    %index = arith.addi %start, %mc : tensor<128x128xi32>
    %mp = tt.splat %matrix : !tt.ptr<bf16> -> tensor<128x128x!tt.ptr<bf16>>
    %ms = tt.addptr %mp, %index : tensor<128x128x!tt.ptr<bf16>>, tensor<128x128xi32>
    %rhs = tt.load %ms : tensor<128x128x!tt.ptr<bf16>>
    %acc = arith.constant dense<0.0> : tensor<64x128xf32>
    %rotated = tt.dot %lhs, %rhs, %acc, inputPrecision = ieee : tensor<64x128xbf16> * tensor<128x128xbf16> -> tensor<64x128xf32>
    %input = tt.reshape %rotated : tensor<64x128xf32> -> !tile

    // Map the eight blocks in each row back to unpermuted output
    // positions. Fox uses those positions to key its E4M3 draws.
    %blocks = tt.make_range {start = 0 : i32, end = 512 : i32} : !rows
    %blocks_wide = arith.constant dense<8> : !rows
    %y = tt.splat %first_row : i32 -> !rows
    %x = tt.splat %tile_x : i32 -> !rows
    %across = tt.splat %tiles_x : i32 -> !rows
    %row_id = arith.divui %blocks, %blocks_wide : !rows
    %block_id = arith.remui %blocks, %blocks_wide : !rows
    %global_row = arith.addi %y, %row_id : !rows
    %tile_base = arith.muli %global_row, %across : !rows
    %tile_id = arith.addi %tile_base, %x : !rows
    %block_base = arith.muli %tile_id, %blocks_wide : !rows
    %rows = arith.addi %block_base, %block_id : !rows
    %row = arith.muli %rows, %blocks_wide : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<512x1xi32>
    %rt = tt.broadcast %r : tensor<512x1xi32> -> !pos
    %dc = tt.make_range {start = 0 : i32, end = 8 : i32} : !cols
    %c = tt.expand_dims %dc {axis = 0 : i32} : !cols -> tensor<1x8xi32>
    %ct = tt.broadcast %c : tensor<1x8xi32> -> !pos
    %offset = arith.addi %rt, %ct : !pos
