    // dH = BF16(dY times W). Both inputs are contiguous row-major BF16.
    %hidden = arith.constant $HIDDEN : i32
    %features = arith.constant $CHANNELS : i32
    %chunk = arith.constant 32 : i32
    %first = arith.constant 0 : i32
    %k = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %k_row = tt.expand_dims %k {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %ak = tt.broadcast %k_row : tensor<1x32xi32> -> !ai
    %stride_b = arith.constant dense<$CHANNELS> : tensor<32xi32>
    %kr = arith.muli %k, %stride_b : tensor<32xi32>
    %k_col = tt.expand_dims %kr {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %bk = tt.broadcast %k_col : tensor<32x1xi32> -> !bi

    %a_block = arith.constant $ROW_STRIDE : i32
    %b_block = arith.constant 128 : i32
    %a_start = arith.muli %iy, %a_block : i32
    %b_start = arith.muli %ix, %b_block : i32
    %pa = tt.addptr %upstream, %a_start : !tt.ptr<bf16>, i32
    %pb_w = tt.addptr %weights, %b_start : !tt.ptr<bf16>, i32
    %a_anchor = tt.splat %pa : !tt.ptr<bf16> -> !ap
    %b_anchor = tt.splat %pb_w : !tt.ptr<bf16> -> !bp

    %stride_a = arith.constant dense<$HIDDEN> : tensor<128xi32>
    %ra = arith.muli %shuffled, %stride_a : tensor<128xi32>
    %ra1 = tt.expand_dims %ra {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %ar = tt.broadcast %ra1 : tensor<128x1xi32> -> !ai
    %bc = tt.broadcast %c1 : tensor<1x128xi32> -> !bi
    %ai = arith.addi %ar, %ak : !ai
    %bi = arith.addi %bc, %bk : !bi
    %a_base = tt.addptr %a_anchor, %ai : !ap, !ai
    %b_base = tt.addptr %b_anchor, %bi : !bp, !bi
    %init = arith.constant dense<0.0> : !tile
    %dot = scf.for %begin = %first to %hidden step %chunk
        iter_args(%acc = %init) -> (!tile) : i32 {
      %offset_b = arith.muli %begin, %features : i32
      %ia = tt.splat %begin : i32 -> !ai
      %ib = tt.splat %offset_b : i32 -> !bi
      %ap = tt.addptr %a_base, %ia : !ap, !ai
      %bp = tt.addptr %b_base, %ib : !bp, !bi
      %ay = tt.load %ap : !ap
      %bw = tt.load %bp : !bp
      %next = tt.dot %ay, %bw, %acc : !a_bf16 * !b_bf16 -> !tile
      scf.yield %next : !tile
    }
    %input = arith.truncf %dot : !tile to !bf16_tile
