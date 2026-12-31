    %raw_$PART = arith.extf %result#$PART : !bits to !tile
    %scaled_$PART = arith.mulf %raw_$PART, %gain : !tile
    %lower_$PART = arith.maximumf %scaled_$PART, %limlo : !tile
    %bounded_$PART = arith.minimumf %lower_$PART, %limhi : !tile
    %encoded_$PART = tt.elementwise_inline_asm "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }"
      {constraints = "=r,f,f,f,f", packed_element = 4 : i32, pure = true}
      %bounded_$PART : !tile -> !bytes
    %hp_$PART = tt.addptr %hb, %$OFFSET : !out_ptr, !offsets
    tt.store %hp_$PART, %encoded_$PART : !out_ptr

    %vx_$PART = arith.muli %$COLUMNS, %vc : !columns
    %vx0_$PART = tt.expand_dims %vx_$PART {axis = 1 : i32} : !columns -> tensor<$Kx1xi32>
    %vx1_$PART = tt.broadcast %vx0_$PART : tensor<$Kx1xi32> -> !vidx
    %vo_$PART = arith.addi %vt1, %vx1_$PART : !vidx
    %vp_$PART = tt.addptr %vb, %vo_$PART : !v_ptr, !vidx
    %permuted_$PART = tt.trans %encoded_$PART {order = array<i32: 1, 0>} : !bytes -> !v
    tt.store %vp_$PART, %permuted_$PART : !v_ptr

    %p_$PART = "tt.reduce"(%raw_$PART) <{axis = 0 : i32}> ({
    ^bb0(%a_$PART: f32, %b_$PART: f32):
      %s_$PART = arith.addf %a_$PART, %b_$PART : f32
      tt.reduce.return %s_$PART : f32
    }) : (!tile) -> !partial
    %pb_$PART = arith.addi %si1, %$COLUMNS : !columns
    %pp_$PART = tt.addptr %sb, %pb_$PART : !sum_ptr, !columns
    tt.store %pp_$PART, %p_$PART : !sum_ptr
