    // The contiguous gradient is a flat sequence of 128-value groups.
    // Each tile starts 8192 values and 512 scale blocks after the last one.
    %tile = tt.get_program_id x : i32
    %tile_x = arith.constant 0 : i32
    %tiles_x = arith.constant 1 : i32
    %height = arith.constant 64 : i32
    %first_row = arith.muli %tile, %height : i32
    %indices = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %tile_size = arith.constant 8192 : i32
    %first = arith.muli %tile, %tile_size : i32
    %base = tt.splat %first : i32 -> tensor<64x128xi32>
    %local_row = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %rr = tt.expand_dims %local_row {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %cc = tt.expand_dims %indices {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %rb = tt.broadcast %rr : tensor<64x1xi32> -> tensor<64x128xi32>
    %cb = tt.broadcast %cc : tensor<1x128xi32> -> tensor<64x128xi32>
    %span = arith.constant dense<128> : tensor<64x128xi32>
    %row_start = arith.muli %rb, %span : tensor<64x128xi32>
    %local = arith.addi %row_start, %cb : tensor<64x128xi32>
    %io = arith.addi %base, %local : tensor<64x128xi32>
    %ip = tt.splat %source : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>>
    %is = tt.addptr %ip, %io : tensor<64x128x!tt.ptr<bf16>>, tensor<64x128xi32>
    %lhs = tt.load %is : tensor<64x128x!tt.ptr<bf16>>
