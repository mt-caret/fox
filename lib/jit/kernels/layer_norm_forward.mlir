module {
  tt.func public @$NAME(
      %input: !tt.ptr<$TYPE> {tt.divisibility = 16 : i32},
      %weight: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %output: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %means: !tt.ptr<f32>, %stdevs: !tt.ptr<f32>) {
    $LOAD

    // Center before squaring to retain small variations around a large mean.
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    // RMSNorm uses an exact zero center. The kind is a compile-time constant.
    %average = arith.mulf %sum, %scale : !row
    %center = arith.constant dense<$CENTER> : tensor<$Rxi1>
    %zeros = arith.constant dense<0.0> : !row
    %mean = arith.select %center, %average, %zeros : tensor<$Rxi1>, !row
    %mean1 = tt.expand_dims %mean {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %mu = tt.broadcast %mean1 : tensor<$Rx1xf32> -> !tile
    %shift = arith.subf %x, %mu : !tile
    %centered = arith.select %mask, %shift, %zero : !mask, !tile
    %square = arith.mulf %centered, %centered : !tile
    %ss = "tt.reduce"(%square) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %variance = arith.mulf %ss, %scale : !row
    %eps = arith.constant dense<$EPS> : !row
    %adjusted = arith.addf %variance, %eps : !row
    %stdev = math.sqrt %adjusted : !row
    %stdev1 = tt.expand_dims %stdev {axis = 1 : i32} : !row -> tensor<$Rx1xf32>
    %sigma = tt.broadcast %stdev1 : tensor<$Rx1xf32> -> !tile
    %z = arith.divf %centered, %sigma : !tile
    %scaled = arith.mulf %z, %w : !tile
    %y = arith.truncf %scaled : !tile to !half_tile

    %ys = tt.splat %output : !tt.ptr<bf16> -> !half_ptrs
    %yp = tt.addptr %ys, %offset : !half_ptrs, !offsets
    tt.store %yp, %y, %mask : !half_ptrs
    %ms = tt.splat %means : !tt.ptr<f32> -> !row_ptrs
    %mp = tt.addptr %ms, %r : !row_ptrs, !rows
    tt.store %mp, %mean : !row_ptrs
    %ss_ptr = tt.splat %stdevs : !tt.ptr<f32> -> !row_ptrs
    %sp = tt.addptr %ss_ptr, %r : !row_ptrs, !rows
    tt.store %sp, %stdev : !row_ptrs
    tt.return
  }
}
