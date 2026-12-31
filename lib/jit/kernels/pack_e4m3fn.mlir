// Write a token-major tile and its transpose from the same scaled E4M3FN codes.
// Grid x covers contiguous feature tiles and y covers complete groups of 128 rows.
!tile = tensor<128x$TNxf32>
!bytes = tensor<128x$TNxi8>
!indices = tensor<128x$TNxi32>
!source_ptrs = tensor<128x$TNx!tt.ptr<$SCALAR>>
!byte_ptrs = tensor<128x$TNx!tt.ptr<i8>>
!transposed = tensor<$TNx128x!tt.ptr<i8>>

!bf16_tile = tensor<128x$TNxbf16>
!mask = tensor<128x$TNxi1>

$DOT_TYPES
module {
  tt.func public @$PROGRAM(
$INPUTS
      %factor: !tt.ptr<f32>,
      %horizontal: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %vertical: !tt.ptr<i8> {tt.divisibility = 16 : i32}$BIAS_PARAMETER) {
    %cols = arith.constant $COLS : i64
    %rows = arith.constant $ROWS : i64
    %block_cols = arith.constant $TN : i64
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
    %h = tt.addptr %horizontal, %start : !tt.ptr<i8>, i64
    %v = tt.addptr %vertical, %other : !tt.ptr<i8>, i64

    %r = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %c = tt.make_range {start = 0 : i32, end = $TN : i32} : tensor<$TNxi32>
    %width = arith.constant dense<$COLS> : tensor<128xi32>
$PERMUTE_ROWS
    %rs = arith.muli $ROW_NUMBER, %width : tensor<128xi32>
    %r1 = tt.expand_dims %rs {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %c1 = tt.expand_dims %c {axis = 0 : i32} : tensor<$TNxi32> -> tensor<1x$TNxi32>
    %xr = tt.broadcast %r1 : tensor<128x1xi32> -> !indices
    %xc = tt.broadcast %c1 : tensor<1x$TNxi32> -> !indices
    %index = arith.addi %xr, %xc : !indices
$LOAD
$TRANSFORM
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

    %height = arith.constant dense<$ROWS> : tensor<$TNxi32>
    %cs = arith.muli %c, %height : tensor<$TNxi32>
    %vc = tt.expand_dims %cs {axis = 1 : i32} : tensor<$TNxi32> -> tensor<$TNx1xi32>
    %vr = tt.expand_dims %r {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %vb = tt.splat %v : !tt.ptr<i8> -> tensor<$TNx1x!tt.ptr<i8>>
    %base = tt.addptr %vb, %vc : tensor<$TNx1x!tt.ptr<i8>>, tensor<$TNx1xi32>
    %bases = tt.broadcast %base : tensor<$TNx1x!tt.ptr<i8>> -> !transposed
    %offset = tt.broadcast %vr : tensor<1x128xi32> -> tensor<$TNx128xi32>
    %vp = tt.addptr %bases, %offset : !transposed, tensor<$TNx128xi32>
$RESTORE_ROWS
    %permuted = tt.trans $BYTE_ORDER {order = array<i32: 1, 0>} : !bytes -> tensor<$TNx128xi8>
    tt.store %vp, %permuted : !transposed

$PARTIAL_SUMS
    tt.return
  }
}
