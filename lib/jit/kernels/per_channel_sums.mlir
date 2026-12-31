    %partial = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (!tile) -> tensor<$TNxf32>
    %row = arith.muli %cy, %cols : i64
    %offset_sum = arith.addi %row, %c0 : i64
    %s = tt.addptr %sums, %offset_sum : !tt.ptr<f32>, i64
    %sb = tt.splat %s : !tt.ptr<f32> -> tensor<$TNx!tt.ptr<f32>>
    %sp = tt.addptr %sb, %c : tensor<$TNx!tt.ptr<f32>>, tensor<$TNxi32>
    tt.store %sp, %partial : tensor<$TNx!tt.ptr<f32>>
