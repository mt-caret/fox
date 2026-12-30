// One CUDA program handles one tile of X[e] @ W[e].
// Prefix endpoints partition sorted rows into contiguous expert runs.
!groups = tensor<$Gxi32>
!m = tensor<$TMxi32>
!n = tensor<$TNxi32>
!k = tensor<$TKxi32>
!mk = tensor<$TMx$TKxbf16>
!kn = tensor<$TKx$TNxbf16>
!am = tensor<$TMx$TKxi1>
!cm = tensor<$TMx$TNxi1>
!ai = tensor<$TMx$TKxi32>
!bi = tensor<$TKx$TNxi32>
!ci = tensor<$TMx$TNxi32>
!ap = tensor<$TMx$TKx!tt.ptr<bf16>>
!bp = tensor<$TKx$TNx!tt.ptr<bf16>>
!cp = tensor<$TMx$TNx!tt.ptr<bf16>>
!acc = tensor<$TMx$TNxf32>
!output = tensor<$TMx$TNxbf16>

module {
  tt.func public @grouped_linear(
      %lhs: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %rhs: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %ends: !tt.ptr<i32>,
      %out: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %column = tt.get_program_id x : i32
    %tile = tt.get_program_id y : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %tm = arith.constant $TM : i32
    %tn = arith.constant $TN : i32
    %tk = arith.constant $TK : i32
    %inner = arith.constant $K : i32
    %cols = arith.constant $N : i32

    // Expert g owns [floor(start/TM)+g, floor(end/TM)+g]. This interval
    // has enough tiles for ceil((end-start)/TM) and at most one spare.
    // The last expert needs no spare when the total is a multiple of TM.
    %g = tt.make_range {start = 0 : i32, end = $G : i32} : !groups
    %t = tt.splat %tile : i32 -> !groups
    %sp = tt.splat %ends : !tt.ptr<i32> -> tensor<$Gx!tt.ptr<i32>>
    %ptr = tt.addptr %sp, %g : tensor<$Gx!tt.ptr<i32>>, !groups
    %offsets = tt.load %ptr : tensor<$Gx!tt.ptr<i32>>
    %width = arith.constant dense<$TM> : !groups
    %chunks = arith.divui %offsets, %width : !groups
    %last = arith.addi %chunks, %g : !groups
    %before = arith.cmpi slt, %last, %t : !groups
    %counts = arith.extui %before : tensor<$Gxi1> to !groups
    %group = "tt.reduce"(%counts) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) : (!groups) -> i32
    %prior = arith.subi %group, %one : i32
    %prev = arith.maxsi %prior, %zero : i32
    %previous = tt.addptr %ends, %prev : !tt.ptr<i32>, i32
    %start1 = tt.load %previous : !tt.ptr<i32>
    %is_first = arith.cmpi eq, %group, %zero : i32
    %start = arith.select %is_first, %zero, %start1 : i32
    %entry = tt.addptr %ends, %group : !tt.ptr<i32>, i32
    %end = tt.load %entry : !tt.ptr<i32>
    %a0 = arith.subi %tile, %group : i32
    %a1 = arith.divui %start, %tm : i32
    %m0 = arith.subi %a0, %a1 : i32
    // Begin at the true group boundary, even when it falls inside a tile.
    %m1 = arith.muli %m0, %tm : i32
    %first = arith.addi %start, %m1 : i32
    %has = arith.cmpi slt, %first, %end : i32
    scf.if %has {
      %n0 = arith.muli %column, %tn : i32
      %bm = tt.splat %first : i32 -> !m
      %bn = tt.splat %n0 : i32 -> !n
      %im = tt.make_range {start = 0 : i32, end = $TM : i32} : !m
      %jn = tt.make_range {start = 0 : i32, end = $TN : i32} : !n
      %k = tt.make_range {start = 0 : i32, end = $TK : i32} : !k
      %i = arith.addi %im, %bm : !m
      %j = arith.addi %jn, %bn : !n
      %limit = tt.splat %end : i32 -> !m
      %live = arith.cmpi slt, %i, %limit : !m
      %mask = tt.expand_dims %live {axis = 1 : i32} : tensor<$TMxi1> -> tensor<$TMx1xi1>
      %am = tt.broadcast %mask : tensor<$TMx1xi1> -> !am
      %cm = tt.broadcast %mask : tensor<$TMx1xi1> -> !cm
      %ak = arith.constant dense<$K> : !m
      %bk = arith.constant dense<$N> : !k
      %ck = arith.constant dense<$N> : !m
      %a_rows = arith.muli %i, %ak : !m
      %a2 = tt.expand_dims %a_rows {axis = 1 : i32} : !m -> tensor<$TMx1xi32>
      %ai = tt.broadcast %a2 : tensor<$TMx1xi32> -> !ai
      %j1 = tt.expand_dims %j {axis = 0 : i32} : !n -> tensor<1x$TNxi32>
      %bj = tt.broadcast %j1 : tensor<1x$TNxi32> -> !bi
      %a_base = tt.splat %lhs : !tt.ptr<bf16> -> !ap
      %bank = arith.muli %group, %inner : i32
      %bk0 = arith.muli %bank, %cols : i32
      %weight = tt.addptr %rhs, %bk0 : !tt.ptr<bf16>, i32
      %b_base = tt.splat %weight : !tt.ptr<bf16> -> !bp
      %a_pad = arith.constant dense<0.0> : !mk
      %init = arith.constant dense<0.0> : !acc

      %result = scf.for %at = %zero to %inner step %tk
          iter_args(%acc = %init) -> (!acc) : i32 {
        %chunk = tt.splat %at : i32 -> !k
        %r = arith.addi %chunk, %k : !k
        %a3 = tt.expand_dims %r {axis = 0 : i32} : !k -> tensor<1x$TKxi32>
        %a4 = tt.broadcast %a3 : tensor<1x$TKxi32> -> !ai
        %a_idx = arith.addi %ai, %a4 : !ai
        %b0 = arith.muli %r, %bk : !k
        %b1 = tt.expand_dims %b0 {axis = 1 : i32} : !k -> tensor<$TKx1xi32>
        %b2 = tt.broadcast %b1 : tensor<$TKx1xi32> -> !bi
        %b_idx = arith.addi %b2, %bj : !bi
        %ap = tt.addptr %a_base, %a_idx : !ap, !ai
        %bp = tt.addptr %b_base, %b_idx : !bp, !bi
        %a = tt.load %ap, %am, %a_pad : !ap
        %b = tt.load %bp : !bp
        %next = tt.dot %a, %b, %acc : !mk * !kn -> !acc
        scf.yield %next : !acc
      }

      %c_rows = arith.muli %i, %ck : !m
      %cr1 = tt.expand_dims %c_rows {axis = 1 : i32} : !m -> tensor<$TMx1xi32>
      %cr = tt.broadcast %cr1 : tensor<$TMx1xi32> -> !ci
      %cc = tt.broadcast %j1 : tensor<1x$TNxi32> -> !ci
      %index = arith.addi %cr, %cc : !ci
      %out_base = tt.splat %out : !tt.ptr<bf16> -> !cp
      %cp = tt.addptr %out_base, %index : !cp, !ci
      %reduced = arith.truncf %result : !acc to !output
      tt.store %cp, %reduced, %cm : !cp
    }
    tt.return
  }
}
