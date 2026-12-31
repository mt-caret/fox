    // Pull back the post-rotation query scale and the rotation.
    %a0 = arith.mulf %dx, %factor : !tile
    %b0 = arith.mulf %dy, %factor : !tile
    %ac = arith.mulf %a0, %cos : !tile
    %as = arith.mulf %a0, %sin : !tile
    %bc = arith.mulf %b0, %cos : !tile
    %bs = arith.mulf %b0, %sin : !tile
    %du = arith.addf %ac, %bs : !tile
    %dv = arith.subf %bc, %as : !tile

    // Pull back z = input / sigma in the same order as Fox's quotient rule.
    %da = arith.divf %du, %sigma : !tile
    %db = arith.divf %dv, %sigma : !tile
    %dau = arith.mulf %da, %u : !tile
    %dbv = arith.mulf %db, %v : !tile
    %term = arith.addf %dau, %dbv : !tile
    %dot = "tt.reduce"(%term) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %val = arith.addf %a, %b : f32
      tt.reduce.return %val : f32
    }) : (!tile) -> !row
    %twice = arith.constant dense<$TWICE> : !row
    %denominator = arith.mulf %rms, %twice : !row
    %dsquare = arith.divf %dot, %denominator : !row
    %dsquare1 = tt.expand_dims %dsquare {axis = 1 : i32} : !row -> tensor<$ROWSx1xf32>
    %adj = tt.broadcast %dsquare1 : tensor<$ROWSx1xf32> -> !tile
    %xa = arith.mulf %x, %adj : !tile
    %yb = arith.mulf %y, %adj : !tile
    %a1 = arith.subf %da, %xa : !tile
    %b1 = arith.subf %db, %yb : !tile
    %left = arith.subf %a1, %xa : !tile
    %right = arith.subf %b1, %yb : !tile
