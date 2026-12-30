    %program = tt.get_program_id x : i32
    %height = arith.constant $R : i32
    %start = arith.muli %program, %height : i32
    %base = tt.splat %start : i32 -> !rows
    %delta = tt.make_range {start = 0 : i32, end = $R : i32} : !rows
    %r = arith.addi %base, %delta : !rows
    %c = tt.make_range {start = 0 : i32, end = $C : i32} : !columns
    %stride = arith.constant dense<$W> : !rows
    %first = arith.muli %r, %stride : !rows
    %first1 = tt.expand_dims %first {axis = 1 : i32} : !rows -> tensor<$Rx1xi32>
    %c1 = tt.expand_dims %c {axis = 0 : i32} : !columns -> tensor<1x$Cxi32>
    %row_offset = tt.broadcast %first1 : tensor<$Rx1xi32> -> !offsets
    %col_offset = tt.broadcast %c1 : tensor<1x$Cxi32> -> !offsets
    %offset = arith.addi %row_offset, %col_offset : !offsets
    %length = arith.constant dense<$W> : !columns
    %valid = arith.cmpi slt, %c, %length : !columns
    %valid1 = tt.expand_dims %valid {axis = 0 : i32} : !valid -> tensor<1x$Cxi1>
    %mask = tt.broadcast %valid1 : tensor<1x$Cxi1> -> !mask

    %scale = arith.constant dense<$SCALE> : !row
    %zero = arith.constant dense<0.0> : !tile
    %zero_col = arith.constant dense<0.0> : !column
    %xs = tt.splat %input : !tt.ptr<$TYPE> -> !tile_ptrs
    %xp = tt.addptr %xs, %offset : !tile_ptrs, !offsets
    %pad = arith.constant dense<0.0> : !input_tile
    $RAW = tt.load %xp, %mask, %pad : !tile_ptrs
    $EXTEND
    %ws = tt.splat %weight : !tt.ptr<f32> -> !column_ptrs
    %wp = tt.addptr %ws, %c : !column_ptrs, !columns
    %gain = tt.load %wp, %valid, %zero_col : !column_ptrs
    %gain1 = tt.expand_dims %gain {axis = 0 : i32} : !column -> tensor<1x$Cxf32>
    %w = tt.broadcast %gain1 : tensor<1x$Cxf32> -> !tile
