// Each program owns one complete output tile of X[group]^T dY[group].
// Compute the contiguous row range from its group histogram. A partial
// row tile loads zeros beyond the end. An empty group stores zeros too.
!groups = tensor<$Gxi32>
!sizes = tensor<$Gxi64>
!m = tensor<$TMxi32>
!n = tensor<$TNxi32>
!k = tensor<$TKxi32>
!mk = tensor<$TMx$TKxbf16>
!km = tensor<$TKx$TMxbf16>
!kn = tensor<$TKx$TNxbf16>
!am = tensor<$TKx$TMxi1>
!bm = tensor<$TKx$TNxi1>
!ai = tensor<$TKx$TMxi32>
!bi = tensor<$TKx$TNxi32>
!ci = tensor<$TMx$TNxi32>
!ap = tensor<$TKx$TMx!tt.ptr<bf16>>
!bp = tensor<$TKx$TNx!tt.ptr<bf16>>
!cp = tensor<$TMx$TNx!tt.ptr<bf16>>
!acc = tensor<$TMx$TNxf32>
!output = tensor<$TMx$TNxbf16>

module {
  tt.func public @grouped_outer(
      %lhs: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %rhs: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %sizes: !tt.ptr<i64>,
      %out: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %column = tt.get_program_id x : i32
    %row = tt.get_program_id y : i32
    %group = tt.get_program_id z : i32
    %g = tt.make_range {start = 0 : i32, end = $G : i32} : !groups
    %groups = tt.splat %group : i32 -> !groups
    %before = arith.cmpi slt, %g, %groups : !groups
    %zeros = arith.constant dense<0> : !groups
    %sp = tt.splat %sizes : !tt.ptr<i64> -> tensor<$Gx!tt.ptr<i64>>
    %ptr = tt.addptr %sp, %g : tensor<$Gx!tt.ptr<i64>>, !groups
    %counts = tt.load %ptr : tensor<$Gx!tt.ptr<i64>>
    %small = arith.trunci %counts : !sizes to !groups
    %earlier = arith.select %before, %small, %zeros : tensor<$Gxi1>, !groups
    %start = "tt.reduce"(%earlier) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) : (!groups) -> i32
    %entry = tt.addptr %sizes, %group : !tt.ptr<i64>, i32
    %count64 = tt.load %entry : !tt.ptr<i64>
    %count = arith.trunci %count64 : i64 to i32
    %end = arith.addi %start, %count : i32
    %limit = tt.splat %end : i32 -> !k

    %tm = arith.constant $TM : i32
    %tn = arith.constant $TN : i32
    %tk = arith.constant $TK : i32
    %m0 = arith.muli %row, %tm : i32
    %n0 = arith.muli %column, %tn : i32
    %bm = tt.splat %m0 : i32 -> !m
    %bn = tt.splat %n0 : i32 -> !n
    %im = tt.make_range {start = 0 : i32, end = $TM : i32} : !m
    %jn = tt.make_range {start = 0 : i32, end = $TN : i32} : !n
    %k = tt.make_range {start = 0 : i32, end = $TK : i32} : !k
    %i = arith.addi %im, %bm : !m
    %j = arith.addi %jn, %bn : !n
    %i1 = tt.expand_dims %i {axis = 0 : i32} : !m -> tensor<1x$TMxi32>
    %j1 = tt.expand_dims %j {axis = 0 : i32} : !n -> tensor<1x$TNxi32>
    %ai = tt.broadcast %i1 : tensor<1x$TMxi32> -> !ai
    %bj = tt.broadcast %j1 : tensor<1x$TNxi32> -> !bi
    %width_m = arith.constant dense<$M> : !k
    %width_n = arith.constant dense<$N> : !k
    %a_base = tt.splat %lhs : !tt.ptr<bf16> -> !ap
    %b_base = tt.splat %rhs : !tt.ptr<bf16> -> !bp
    %a_pad = arith.constant dense<0.0> : !km
    %b_pad = arith.constant dense<0.0> : !kn
    %init = arith.constant dense<0.0> : !acc

    %result = scf.for %first = %start to %end step %tk
        iter_args(%acc = %init) -> (!acc) : i32 {
      %chunk = tt.splat %first : i32 -> !k
      %r = arith.addi %chunk, %k : !k
      %mask = arith.cmpi slt, %r, %limit : !k
      %mask1 = tt.expand_dims %mask {axis = 1 : i32} : tensor<$TKxi1> -> tensor<$TKx1xi1>
      %am = tt.broadcast %mask1 : tensor<$TKx1xi1> -> !am
      %bmask = tt.broadcast %mask1 : tensor<$TKx1xi1> -> !bm
      %a0 = arith.muli %r, %width_m : !k
      %b0 = arith.muli %r, %width_n : !k
      %a1 = tt.expand_dims %a0 {axis = 1 : i32} : !k -> tensor<$TKx1xi32>
      %b1 = tt.expand_dims %b0 {axis = 1 : i32} : !k -> tensor<$TKx1xi32>
      %a2 = tt.broadcast %a1 : tensor<$TKx1xi32> -> !ai
      %b2 = tt.broadcast %b1 : tensor<$TKx1xi32> -> !bi
      %a_idx = arith.addi %a2, %ai : !ai
      %b_idx = arith.addi %b2, %bj : !bi
      %ap = tt.addptr %a_base, %a_idx : !ap, !ai
      %bp = tt.addptr %b_base, %b_idx : !bp, !bi
      %a = tt.load %ap, %am, %a_pad : !ap
      %b = tt.load %bp, %bmask, %b_pad : !bp
      %at = tt.trans %a {order = array<i32: 1, 0>} : !km -> !mk
      %next = tt.dot %at, %b, %acc : !mk * !kn -> !acc
      scf.yield %next : !acc
    }

    %height = arith.constant $M : i32
    %base = arith.muli %group, %height : i32
    %offset = tt.splat %base : i32 -> !m
    %row_index = arith.addi %i, %offset : !m
    %width = arith.constant dense<$N> : !m
    %first_col = arith.muli %row_index, %width : !m
    %cr1 = tt.expand_dims %first_col {axis = 1 : i32} : !m -> tensor<$TMx1xi32>
    %cr = tt.broadcast %cr1 : tensor<$TMx1xi32> -> !ci
    %cc = tt.broadcast %j1 : tensor<1x$TNxi32> -> !ci
    %index = arith.addi %cr, %cc : !ci
    %out_base = tt.splat %out : !tt.ptr<bf16> -> !cp
    %cp = tt.addptr %out_base, %index : !cp, !ci
    %reduced = arith.truncf %result : !acc to !output
    tt.store %cp, %reduced : !cp
    tt.return
  }
}
