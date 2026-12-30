    %dxx = arith.mulf %dx, %x : !tile
    %dyy = arith.mulf %dy, %y : !tile
    %dtotal = arith.addf %dxx, %dyy : !tile
    %dsum = "tt.reduce"(%dtotal) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %val = arith.addf %a, %b : f32
      tt.reduce.return %val : f32
    }) : (!tile) -> !row
    %dmean = arith.mulf %dsum, %inverse_depth : !row
    %dsigma = arith.divf %dmean, %rms : !row
    %dsigma1 = tt.expand_dims %dsigma {axis = 1 : i32} : !row -> tensor<2x1xf32>
    %ds = tt.broadcast %dsigma1 : tensor<2x1xf32> -> !tile
    %ud = arith.mulf %u, %ds : !tile
    %vd = arith.mulf %v, %ds : !tile
    %nx = arith.subf %dx, %ud : !tile
    %ny = arith.subf %dy, %vd : !tile
    %du = arith.divf %nx, %sigma : !tile
    %dv = arith.divf %ny, %sigma : !tile
