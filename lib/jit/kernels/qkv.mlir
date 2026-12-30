// A program owns two adjacent query/key rows and one full row of values.
// The rows never cross a token. Splitting each head into its real and
// imaginary halves avoids transposing or repacking the projection.
!row = tensor<2xf32>
!rows = tensor<2xi32>
!columns = tensor<$Kxi32>
!table = tensor<$Kxf32>
!table_ptr = tensor<$Kx!tt.ptr<f32>>
!tile = tensor<2x$Kxf32>
!bits = tensor<2x$Kxbf16>
!ptrs = tensor<2x$Kx!tt.ptr<bf16>>
!offsets = tensor<2x$Kxi32>
!copy = tensor<$DEPTHxbf16>
!vptrs = tensor<$DEPTHx!tt.ptr<bf16>>
!vindices = tensor<$DEPTHxi32>

module {
  tt.func public @$NAME(
      %input: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %cosine: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %sine: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      $DIRECTION
      %out: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %program = tt.get_program_id x : i32
    %groups = arith.constant $HEADS : i32
    %token = arith.divui %program, %groups : i32
    %group = arith.remui %program, %groups : i32
    %sequence = arith.constant $TIME : i32
    %pos = arith.remui %token, %sequence : i32
    %stride = arith.constant $STRIDE : i32
    %base = arith.muli %token, %stride : i32
    %height = arith.constant 2 : i32
    %start = arith.muli %group, %height : i32
    %first = tt.splat %start : i32 -> !rows
    %delta = tt.make_range {start = 0 : i32, end = 2 : i32} : !rows
    %r = arith.addi %first, %delta : !rows
    %c = tt.make_range {start = 0 : i32, end = $K : i32} : !columns
    %heads = arith.constant dense<$HEADS> : !rows
    %query = arith.cmpi slt, %r, %heads : !rows
    %qscale = arith.constant dense<$SCALE> : !row
    %unity = arith.constant dense<1.0> : !row
    %scale = arith.select %query, %qscale, %unity : tensor<2xi1>, !row
    %scale1 = tt.expand_dims %scale {axis = 1 : i32} : !row -> tensor<2x1xf32>
    %factor = tt.broadcast %scale1 : tensor<2x1xf32> -> !tile

    %half = arith.constant $K : i32
    %index = arith.muli %pos, %half : i32
    %index1 = tt.splat %index : i32 -> !columns
    %angle = arith.addi %index1, %c : !columns
    %cs = tt.splat %cosine : !tt.ptr<f32> -> !table_ptr
    %cp = tt.addptr %cs, %angle : !table_ptr, !columns
    %cos0 = tt.load %cp : !table_ptr
    %cos1 = tt.expand_dims %cos0 {axis = 0 : i32} : !table -> tensor<1x$Kxf32>
    %cos = tt.broadcast %cos1 : tensor<1x$Kxf32> -> !tile
    %ss = tt.splat %sine : !tt.ptr<f32> -> !table_ptr
    %sp = tt.addptr %ss, %angle : !table_ptr, !columns
    %sin0 = tt.load %sp : !table_ptr
    %sin1 = tt.expand_dims %sin0 {axis = 0 : i32} : !table -> tensor<1x$Kxf32>
    %sin = tt.broadcast %sin1 : tensor<1x$Kxf32> -> !tile

    %base1 = tt.splat %base : i32 -> !rows
    %width = arith.constant dense<$DEPTH> : !rows
    %r1 = arith.muli %r, %width : !rows
    %r2 = arith.addi %base1, %r1 : !rows
    %r3 = tt.expand_dims %r2 {axis = 1 : i32} : !rows -> tensor<2x1xi32>
    %c1 = tt.expand_dims %c {axis = 0 : i32} : !columns -> tensor<1x$Kxi32>
    %row_offset = tt.broadcast %r3 : tensor<2x1xi32> -> !offsets
    %col_offset = tt.broadcast %c1 : tensor<1x$Kxi32> -> !offsets
    %lo = arith.addi %row_offset, %col_offset : !offsets
    %step = arith.constant dense<$K> : !offsets
    %hi = arith.addi %lo, %step : !offsets
    %xs = tt.splat %input : !tt.ptr<bf16> -> !ptrs
    %xp = tt.addptr %xs, %lo : !ptrs, !offsets
    %xq = tt.addptr %xs, %hi : !ptrs, !offsets
    %re = tt.load %xp : !ptrs
    %im = tt.load %xq : !ptrs
    %x = arith.extf %re : !bits to !tile
    %y = arith.extf %im : !bits to !tile
    $LOAD

    %xx = arith.mulf %x, %x : !tile
    %yy = arith.mulf %y, %y : !tile
    %square = arith.addf %xx, %yy : !tile
    %sum = "tt.reduce"(%square) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %inverse_depth = arith.constant dense<$INVERSE> : !row
    %mean = arith.mulf %sum, %inverse_depth : !row
    %eps = arith.constant dense<$EPS> : !row
    %adjusted = arith.addf %mean, %eps : !row
    %rms = math.sqrt %adjusted : !row
    %sigma1 = tt.expand_dims %rms {axis = 1 : i32} : !row -> tensor<2x1xf32>
    %sigma = tt.broadcast %sigma1 : tensor<2x1xf32> -> !tile
    %u = arith.divf %x, %sigma : !tile
    %v = arith.divf %y, %sigma : !tile

    $TRANSFORM
    %result0 = arith.truncf %left : !tile to !bits
    %result1 = arith.truncf %right : !tile to !bits
    %outputs = tt.splat %out : !tt.ptr<bf16> -> !ptrs
    %out0 = tt.addptr %outputs, %lo : !ptrs, !offsets
    %out1 = tt.addptr %outputs, %hi : !ptrs, !offsets
    tt.store %out0, %result0 : !ptrs
    tt.store %out1, %result1 : !ptrs

    // The derivative with respect to V is the identity.
    %vstart = arith.constant $QKEND : i32
    %amount = arith.constant $DEPTH : i32
    %block = arith.muli %group, %amount : i32
    %relative = arith.addi %vstart, %block : i32
    %absolute = arith.addi %base, %relative : i32
    %vbase = tt.splat %absolute : i32 -> !vindices
    %indices = tt.make_range {start = 0 : i32, end = $DEPTH : i32} : !vindices
    %offsets = arith.addi %vbase, %indices : !vindices
    %vin = tt.splat $VALUES : !tt.ptr<bf16> -> !vptrs
    %vout = tt.splat %out : !tt.ptr<bf16> -> !vptrs
    %src = tt.addptr %vin, %offsets : !vptrs, !vindices
    %dst = tt.addptr %vout, %offsets : !vptrs, !vindices
    %values = tt.load %src : !vptrs
    tt.store %dst, %values : !vptrs
    tt.return
  }
}
