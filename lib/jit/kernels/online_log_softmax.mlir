// Each program maintains a running maximum and a sum of exponentials
// relative to that maximum. Rows need not be a multiple of the tile size.
!offsets = tensor<4096xi32>
!mask = tensor<4096xi1>
!logits = tensor<4096xbf16>
!values = tensor<4096xf32>
!ptrs = tensor<4096x!tt.ptr<bf16>>
module {
  tt.func public @online_log_softmax(
      %input: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %maxima: !tt.ptr<f32>, %logs: !tt.ptr<f32>) {
    %pad = arith.constant dense<0xFF80> : !logits
    %tile = arith.constant 4096 : i32
    %zero = arith.constant 0 : i32
    %widths = arith.constant dense<$WIDTH> : !offsets
    %initial_sum = arith.constant 0.000000e+00 : f32
    // Start below the smallest finite Bfloat16 value. A first tile
    // containing only -infinity then contributes zero without inf - inf.
    %initial_max = arith.constant 0xFF7FFFFF : f32
    %width = arith.constant $WIDTH : i32
    %row = tt.get_program_id x : i32
    %lane = tt.make_range {end = 4096 : i32, start = 0 : i32} : !offsets
    // A batch can exceed 2^31 elements. Widen just the row address,
    // leaving the tile loop and its vector of column indices in i32.
    %row64 = arith.extui %row : i32 to i64
    %width64 = arith.extui %width : i32 to i64
    %start = arith.muli %row64, %width64 : i64
    %ptr = tt.addptr %input, %start : !tt.ptr<bf16>, i64
    %ptrs = tt.splat %ptr : !tt.ptr<bf16> -> !ptrs
    %stats:2 = scf.for %base = %zero to %width step %tile
        iter_args(%m = %initial_max, %s = %initial_sum) -> (f32, f32) : i32 {
      %bases = tt.splat %base : i32 -> !offsets
      %col = arith.addi %lane, %bases : !offsets
      %valid = arith.cmpi slt, %col, %widths : !offsets
      %p = tt.addptr %ptrs, %col : !ptrs, !offsets
      %half = tt.load %p, %valid, %pad : !ptrs
      %x = arith.extf %half : !logits to !values
      %peak = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %v = arith.maxnumf %a, %b : f32
        tt.reduce.return %v : f32
      }) : (!values) -> f32
      %next_m = arith.maxnumf %m, %peak : f32
      %shift = arith.subf %m, %next_m : f32
      %ratio = math.exp %shift : f32
      %previous = arith.mulf %s, %ratio : f32
      %center = tt.splat %next_m : f32 -> !values
      %z = arith.subf %x, %center : !values
      %e = math.exp %z : !values
      %sum = "tt.reduce"(%e) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %v = arith.addf %a, %b : f32
        tt.reduce.return %v : f32
      }) : (!values) -> f32
      %next_s = arith.addf %previous, %sum : f32
      scf.yield %next_m, %next_s : f32, f32
    }
    %log = math.log %stats#1 : f32
    %mp = tt.addptr %maxima, %row : !tt.ptr<f32>, i32
    tt.store %mp, %stats#0 : !tt.ptr<f32>
    %lp = tt.addptr %logs, %row : !tt.ptr<f32>, i32
    tt.store %lp, %log : !tt.ptr<f32>
    tt.return
  }
}
