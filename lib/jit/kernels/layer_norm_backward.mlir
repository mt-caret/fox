module {
  tt.func public @$NAME(
      %input: !tt.ptr<$TYPE> {tt.divisibility = 16 : i32},
      %weight: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %cotangent: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %means: !tt.ptr<f32>, %stdevs: !tt.ptr<f32>,
      %skip: !tt.ptr<$TYPE> {tt.divisibility = 16 : i32},
      %dx_out: !tt.ptr<$TYPE> {tt.divisibility = 16 : i32},
      %dw_out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    $LOAD

    // Recover the unrounded z from two saved floats per row.
    %ms = tt.splat %means : !tt.ptr<f32> -> !row_ptrs
    %mp = tt.addptr %ms, %r : !row_ptrs, !rows
    %mean = tt.load %mp : !row_ptrs
    %ss = tt.splat %stdevs : !tt.ptr<f32> -> !row_ptrs
    %sp = tt.addptr %ss, %r : !row_ptrs, !rows
    %stdev = tt.load %sp : !row_ptrs
    %mean1 = tt.expand_dims %mean {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %mu = tt.broadcast %mean1 : tensor<$Rx1xf32> -> !tile
    %stdev1 = tt.expand_dims %stdev {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %sigma = tt.broadcast %stdev1 : tensor<$Rx1xf32> -> !tile
    %centered = arith.subf %x, %mu : !tile
    %normalized = arith.divf %centered, %sigma : !tile
    %z = arith.select %mask, %normalized, %zero : !mask, !tile

    // g = dy * w, dc = (g - z * mean(z * g)) / sigma.
    %zero_half = arith.constant dense<0.0> : !half_tile
    %ys = tt.splat %cotangent : !tt.ptr<bf16> -> !half_ptrs
    %yp = tt.addptr %ys, %offset : !half_ptrs, !offsets
    %dy_half = tt.load %yp, %mask, %zero_half : !half_ptrs
    %dy = arith.extf %dy_half : !half_tile to !tile
    %g = arith.mulf %dy, %w : !tile
    %product = arith.mulf %z, %g : !tile
    %dot = "tt.reduce"(%product) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %projection = arith.mulf %dot, %scale : !row
    %projection1 = tt.expand_dims %projection {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %factor = tt.broadcast %projection1 : tensor<$Rx1xf32> -> !tile
    %parallel = arith.mulf %z, %factor : !tile
    %orthogonal = arith.subf %g, %parallel : !tile
    %dc = arith.divf %orthogonal, %sigma : !tile

    // Center the actual derivative. Moving this subtraction before the
    // projection would assume rounded z has exactly zero mean.
    %sum_dc = "tt.reduce"(%dc) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %mean_dc = arith.mulf %sum_dc, %scale : !row
    %mean_dc1 = tt.expand_dims %mean_dc {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %correction = tt.broadcast %mean_dc1 : tensor<$Rx1xf32> -> !tile
    // The derivative of an uncentered input is the identity for RMSNorm.
    %derivative = arith.subf %dc, %correction : !tile
    %center = arith.constant dense<$CENTER> : !mask
    %dx = arith.select %center, %derivative, %dc : !mask, !tile
    %has_skip = arith.constant dense<$SKIP> : !mask
    %read_skip = arith.andi %mask, %has_skip : !mask
    %residuals = tt.splat %skip : !tt.ptr<$TYPE> -> !tile_ptrs
    %residual_ptr = tt.addptr %residuals, %offset : !tile_ptrs, !offsets
    %residual = tt.load %residual_ptr, %read_skip, %pad : !tile_ptrs
    $NARROW
    %total = arith.addf %residual, $DELTA : !input_tile
    %dxs = tt.splat %dx_out : !tt.ptr<$TYPE> -> !tile_ptrs
    %dxp = tt.addptr %dxs, %offset : !tile_ptrs, !offsets
    tt.store %dxp, %total, %mask : !tile_ptrs

    // One partial gain gradient per program. XLA sums across programs.
    %dw = arith.mulf %dy, %z : !tile
    %partial = "tt.reduce"(%dw) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !column
    %width = arith.constant $W : i32
    %offset_dw = arith.muli %program, %width : i32
    %partial_ptr = tt.addptr %dw_out, %offset_dw : !tt.ptr<f32>, i32
    %dws = tt.splat %partial_ptr : !tt.ptr<f32> -> !column_ptrs
    %dwp = tt.addptr %dws, %c : !column_ptrs, !columns
    tt.store %dwp, %partial, %valid : !column_ptrs
    tt.return
  }
}
