// Up-projection VJP for y = relu(pre)^2. Round its cotangent to BF16
// before using it for the FP32 bias reduction and both E4M3FN matrices.
// Grid x covers contiguous feature tiles and y covers complete groups of 128 rows.
!tile = tensor<128x32xf32>
!bytes = tensor<128x32xi8>
!indices = tensor<128x32xi32>
!source_ptrs = tensor<128x32x!tt.ptr<bf16>>
!byte_ptrs = tensor<128x32x!tt.ptr<i8>>
!transposed = tensor<32x128x!tt.ptr<i8>>

!bf16_tile = tensor<128x32xbf16>
!mask = tensor<128x32xi1>

module {
  tt.func public @squared_relu_vjp(
      %gradient: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %pre: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %factor: !tt.ptr<f32>,
      %horizontal: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %vertical: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %sums: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cols = arith.constant $COLS : i64
    %rows = arith.constant $ROWS : i64
    %block_cols = arith.constant 32 : i64
    %block_rows = arith.constant 128 : i64
    %ix = tt.get_program_id x : i32
    %iy = tt.get_program_id y : i32
    %cx = arith.extui %ix : i32 to i64
    %cy = arith.extui %iy : i32 to i64
    %c0 = arith.muli %cx, %block_cols : i64
    %r0 = arith.muli %cy, %block_rows : i64
    %start_row = arith.muli %r0, %cols : i64
    %start = arith.addi %start_row, %c0 : i64
    %start_col = arith.muli %c0, %rows : i64
    %other = arith.addi %start_col, %r0 : i64
    %g = tt.addptr %gradient, %start : !tt.ptr<bf16>, i64
    %h = tt.addptr %horizontal, %start : !tt.ptr<i8>, i64
    %v = tt.addptr %vertical, %other : !tt.ptr<i8>, i64

    %r = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %c = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %width = arith.constant dense<$COLS> : tensor<128xi32>
    %rs = arith.muli %r, %width : tensor<128xi32>
    %r1 = tt.expand_dims %rs {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %c1 = tt.expand_dims %c {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %xr = tt.broadcast %r1 : tensor<128x1xi32> -> !indices
    %xc = tt.broadcast %c1 : tensor<1x32xi32> -> !indices
    %index = arith.addi %xr, %xc : !indices
    %gb = tt.splat %g : !tt.ptr<bf16> -> !source_ptrs
    %gp = tt.addptr %gb, %index : !source_ptrs, !indices
    %input = tt.load %gp : !source_ptrs
    %pg = tt.addptr %pre, %start : !tt.ptr<bf16>, i64
    %pb = tt.splat %pg : !tt.ptr<bf16> -> !source_ptrs
    %pp = tt.addptr %pb, %index : !source_ptrs, !indices
    %raw = tt.load %pp : !source_ptrs
    %p = arith.extf %raw : !bf16_tile to !tile
    %incoming = arith.extf %input : !bf16_tile to !tile
    %zero = arith.constant dense<0.0> : !tile
    %positive = arith.cmpf ogt, %p, %zero : !tile
    // A saturated contraction passes +0 to the multiply, even for a nonfinite
    // incoming gradient. Do not move the select past the multiply (inf * 0).
    %bound = arith.constant dense<$BOUNDED> : !mask
    %cutoff = arith.constant dense<$FIRST_SATURATED> : !tile
    %saturated = arith.cmpf oge, %p, %cutoff : !tile
    %stop = arith.andi %bound, %saturated : !mask
    %dy = arith.select %stop, %zero, %incoming : !mask, !tile
    // The pullback adds two BF16 products. Preserve the rounding before
    // doubling as well, including at the BF16 subnormal boundary.
    %product = arith.mulf %p, %dy : !tile
    %bf_product = arith.truncf %product : !tile to !bf16_tile
    %term = arith.extf %bf_product : !bf16_tile to !tile
    %twice = arith.addf %term, %term : !tile
    %gated = arith.select %positive, %twice, %zero : !mask, !tile
    %rounded = arith.truncf %gated : !tile to !bf16_tile
    %x = arith.extf %rounded : !bf16_tile to !tile
    %alpha = tt.load %factor : !tt.ptr<f32>
    %scale = tt.splat %alpha : f32 -> !tile
    %scaled = arith.mulf %x, %scale : !tile
    %lo = arith.constant dense<-448.0> : !tile
    %hi = arith.constant dense<448.0> : !tile
    %lower = arith.maximumf %scaled, %lo : !tile
    %bounded = arith.minimumf %lower, %hi : !tile
    // On SM89 and later, converting F32 pairs directly avoids a second rounding
    // through F16. The first instruction places lane 0 in the low byte of lo.
    // Keep clipping and the unrounded channel sums identical across implementations.
    %encoded = tt.elementwise_inline_asm "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }"
      {constraints = "=r,f,f,f,f", packed_element = 4 : i32, pure = true}
      %bounded : !tile -> !bytes
    %hb = tt.splat %h : !tt.ptr<i8> -> !byte_ptrs
    %hp = tt.addptr %hb, %index : !byte_ptrs, !indices
    tt.store %hp, %encoded : !byte_ptrs

    %height = arith.constant dense<$ROWS> : tensor<32xi32>
    %cs = arith.muli %c, %height : tensor<32xi32>
    %vc = tt.expand_dims %cs {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %vr = tt.expand_dims %r {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %vb = tt.splat %v : !tt.ptr<i8> -> tensor<32x1x!tt.ptr<i8>>
    %base = tt.addptr %vb, %vc : tensor<32x1x!tt.ptr<i8>>, tensor<32x1xi32>
    %bases = tt.broadcast %base : tensor<32x1x!tt.ptr<i8>> -> !transposed
    %offset = tt.broadcast %vr : tensor<1x128xi32> -> tensor<32x128xi32>
    %vp = tt.addptr %bases, %offset : !transposed, tensor<32x128xi32>
    %permuted = tt.trans %encoded {order = array<i32: 1, 0>} : !bytes -> tensor<32x128xi8>
    tt.store %vp, %permuted : !transposed

    %partial = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (!tile) -> tensor<32xf32>
    %row = arith.muli %cy, %cols : i64
    %offset_sum = arith.addi %row, %c0 : i64
    %s = tt.addptr %sums, %offset_sum : !tt.ptr<f32>, i64
    %sb = tt.splat %s : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %sp = tt.addptr %sb, %c : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %sp, %partial : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
