// Both operands are physically row-major E4M3FN codes. The contraction
// input gradient uses the 768-wide hidden state as its reduction axis.
    %hidden = arith.constant 768 : i32
    %chunk = arith.constant 128 : i32
    %first = arith.constant 0 : i32
    %k = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %k_row = tt.expand_dims %k {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %ak = tt.broadcast %k_row : tensor<1x128xi32> -> !ai
    %bk = tt.broadcast %k_row : tensor<1x128xi32> -> !bi

    %a_block = arith.constant 98304 : i32
    %b_block = arith.constant 24576 : i32
    %a_start = arith.muli %iy, %a_block : i32
    %b_start = arith.muli %ix, %b_block : i32
    %pa = tt.addptr %codes, %a_start : !tt.ptr<i8>, i32
    %pb_w = tt.addptr %weights, %b_start : !tt.ptr<i8>, i32
    %a_anchor = tt.splat %pa : !tt.ptr<i8> -> !ap
    %b_anchor = tt.splat %pb_w : !tt.ptr<i8> -> !bp

    %stride_a = arith.constant dense<768> : tensor<128xi32>
    %stride_b = arith.constant dense<768> : tensor<32xi32>
    %ra = arith.muli %r, %stride_a : tensor<128xi32>
    %cb = arith.muli %c, %stride_b : tensor<32xi32>
    %ra1 = tt.expand_dims %ra {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %cb1 = tt.expand_dims %cb {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %ar = tt.broadcast %ra1 : tensor<128x1xi32> -> !ai
    %bc = tt.broadcast %cb1 : tensor<32x1xi32> -> !bi
    %ai = arith.addi %ar, %ak : !ai
    %bi = arith.addi %bc, %bk : !bi
    %a_base = tt.addptr %a_anchor, %ai : !ap, !ai
    %b_base = tt.addptr %b_anchor, %bi : !bp, !bi
    %init = arith.constant dense<0.0> : !tile
    %dot = scf.for %begin = %first to %hidden step %chunk
        iter_args(%acc = %init) -> (!tile) : i32 {
      %ia = tt.splat %begin : i32 -> !ai
      %ib = tt.splat %begin : i32 -> !bi
      %ap = tt.addptr %a_base, %ia : !ap, !ai
      %bp = tt.addptr %b_base, %ib : !bp, !bi
      %ay = tt.load %ap : !ap
      %bw = tt.load %bp : !bp
      %a8 = tt.bitcast %ay : !a_bytes -> !a_fp8
      %b8 = tt.bitcast %bw : !b_bytes -> !b_fp8
      %bt = tt.trans %b8 {order = array<i32: 1, 0>} : !b_fp8 -> !b_t
      %partial_dot = tt.dot %a8, %bt, %init : !a_fp8 * !b_t -> !tile
      // Prevent Triton's combine pass from turning an independent FP32 sum
      // back into one MMA accumulator across all 768 coordinates.
      %next = tt.elementwise_inline_asm "add.rn.f32 $0, $1, $2;"
        {constraints = "=f,f,f", packed_element = 1 : i32, pure = true}
        %acc, %partial_dot : !tile, !tile -> !tile
      scf.yield %next : !tile
    }
    // Undo the two fixed scales before the original Bfloat16 rounding.
    %inv = arith.constant dense<$RESCALE> : !tile
    %rescaled = arith.mulf %dot, %inv : !tile
    %input = arith.truncf %rescaled : !tile to !bf16_tile
