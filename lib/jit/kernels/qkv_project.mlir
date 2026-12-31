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
    %sigma1 = tt.expand_dims %rms {axis = 1 : i32} : !row -> tensor<$ROWSx1xf32>
    %sigma = tt.broadcast %sigma1 : tensor<$ROWSx1xf32> -> !tile
    %u = arith.divf %x, %sigma : !tile
    %v = arith.divf %y, %sigma : !tile

    $TRANSFORM
    %result0 = arith.truncf %left : !tile to !bits
    %result1 = arith.truncf %right : !tile to !bits
