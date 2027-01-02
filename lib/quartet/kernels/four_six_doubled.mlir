    %doubled = arith.addf %selected, %selected : !tile
    %codes = arith.fptosi %doubled : !tile to tensor<128x16xi8>
    %vp = tt.splat %values : !tt.ptr<i8> -> tensor<128x16x!tt.ptr<i8>>
    %vs = tt.addptr %vp, %offset : tensor<128x16x!tt.ptr<i8>>, !pos
    tt.store %vs, %codes : tensor<128x16x!tt.ptr<i8>>
