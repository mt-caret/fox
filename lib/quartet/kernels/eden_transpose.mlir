    %tile_x = tt.get_program_id x : i32
    %tile_y = tt.get_program_id y : i32
    %tiles_x = tt.get_num_programs x : i32
    %tiles_y = tt.get_num_programs y : i32
    %n64 = arith.constant 64 : i32
    %n128 = arith.constant 128 : i32
    %first_col = arith.muli %tile_x, %n128 : i32
    %first_row = arith.muli %tile_y, %n64 : i32
    %indices = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
