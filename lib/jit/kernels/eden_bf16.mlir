    // E and its transpose only differ in their row and column strides.
    %unit_stride = arith.constant 1 : i32
    %row_major = arith.muli %tiles_x, %n128 : i32
    %col_major = arith.muli %tiles_y, %n64 : i32
    %row_stride = tt.splat $ROW_STRIDE : i32 -> tensor<64xi32>
    %col_stride = tt.splat $COL_STRIDE : i32 -> tensor<128xi32>
    %r0 = tt.splat %first_row : i32 -> tensor<64xi32>
    %c0 = tt.splat %first_col : i32 -> tensor<128xi32>
    %local_row = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %logical_row = arith.addi %r0, %local_row : tensor<64xi32>
    %logical_col = arith.addi %c0, %indices : tensor<128xi32>
    %ro = arith.muli %logical_row, %row_stride : tensor<64xi32>
    %co = arith.muli %logical_col, %col_stride : tensor<128xi32>
    %rr = tt.expand_dims %ro {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %cc = tt.expand_dims %co {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %rb = tt.broadcast %rr : tensor<64x1xi32> -> tensor<64x128xi32>
    %cb = tt.broadcast %cc : tensor<1x128xi32> -> tensor<64x128xi32>
    %io = arith.addi %rb, %cb : tensor<64x128xi32>
    %ip = tt.splat %source : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>>
    %is = tt.addptr %ip, %io : tensor<64x128x!tt.ptr<bf16>>, tensor<64x128xi32>
    %lhs = tt.load %is : tensor<64x128x!tt.ptr<bf16>>
