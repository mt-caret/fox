    // The forward tensor is indexed by [output_column, output_row].
    // Four original 16-value scale blocks span the 64 output rows.
    %start_in = tt.splat %first_col : i32 -> tensor<128xi32>
    %srcrow = arith.addi %start_in, %indices : tensor<128xi32>
    %tiles = tt.splat %tiles_y : i32 -> tensor<128xi32>
    %which = tt.splat %tile_y : i32 -> tensor<128xi32>
    %sb0 = arith.muli %srcrow, %tiles : tensor<128xi32>
    %sb = arith.addi %sb0, %which : tensor<128xi32>
    %im = arith.constant dense<32> : tensor<128xi32>
    %ip0 = arith.muli %sb, %im : tensor<128xi32>
    %ip1 = tt.expand_dims %ip0 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %ip2 = tt.broadcast %ip1 : tensor<128x1xi32> -> tensor<128x32xi32>
    %ic0 = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %ic1 = tt.expand_dims %ic0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %ic2 = tt.broadcast %ic1 : tensor<1x32xi32> -> tensor<128x32xi32>
    %io = arith.addi %ip2, %ic2 : tensor<128x32xi32>
    %cp = tt.splat %codes_base : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>>
    %ca = tt.addptr %cp, %io : tensor<128x32x!tt.ptr<i8>>, tensor<128x32xi32>
    %code = tt.load %ca : tensor<128x32x!tt.ptr<i8>>
    %wide = arith.extui %code : tensor<128x32xi8> to tensor<128x32xi32>
    %sm = arith.constant dense<4> : tensor<128xi32>
    %sp0 = arith.muli %sb, %sm : tensor<128xi32>
    %sp1 = tt.expand_dims %sp0 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %sp2 = tt.broadcast %sp1 : tensor<128x1xi32> -> tensor<128x4xi32>
    %sc0 = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sc1 = tt.expand_dims %sc0 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %sc2 = tt.broadcast %sc1 : tensor<1x4xi32> -> tensor<128x4xi32>
    %so = arith.addi %sp2, %sc2 : tensor<128x4xi32>
    %ls = tt.splat %scale_base : !tt.ptr<bf16> -> tensor<128x4x!tt.ptr<bf16>>
    %la = tt.addptr %ls, %so : tensor<128x4x!tt.ptr<bf16>>, tensor<128x4xi32>
    %local_bf = tt.load %la : tensor<128x4x!tt.ptr<bf16>>
    %local_fp = arith.extf %local_bf : tensor<128x4xbf16> to tensor<128x4xf32>
    %lex = tt.expand_dims %local_fp {axis = 2 : i32} : tensor<128x4xf32> -> tensor<128x4x1xf32>
    %lb = tt.broadcast %lex : tensor<128x4x1xf32> -> tensor<128x4x8xf32>
    %local = tt.reshape %lb : tensor<128x4x8xf32> -> tensor<128x32xf32>
    %left, %right = tt.elementwise_inline_asm "{ .reg .b8 v, a, b, c; .reg .b32 pair; .reg .b16 even, odd; mov.b32 {v,a,b,c}, $2; cvt.rn.f16x2.e2m1x2 pair, v; mov.b32 {even,odd}, pair; cvt.f32.f16 $0, even; cvt.f32.f16 $1, odd; }" {constraints = "=f,=f,r", packed_element = 1 : i32, pure = true} %wide : tensor<128x32xi32> -> tensor<128x32xf32>, tensor<128x32xf32>
    %global = tt.load %global_base : !tt.ptr<f32>
    %glob = tt.splat %global : f32 -> tensor<128x32xf32>
    %unpacked_even = arith.mulf %left, %local : tensor<128x32xf32>
    %unpacked_odd = arith.mulf %right, %local : tensor<128x32xf32>
    %left_f = arith.mulf %unpacked_even, %glob : tensor<128x32xf32>
    %right_f = arith.mulf %unpacked_odd, %glob : tensor<128x32xf32>
    %pair = tt.join %left_f, %right_f : tensor<128x32xf32> -> tensor<128x32x2xf32>
    %bf_f = tt.reshape %pair : tensor<128x32x2xf32> -> tensor<128x64xf32>
    %bf_d = arith.truncf %bf_f : tensor<128x64xf32> to tensor<128x64xbf16>
    %lhs = tt.trans %bf_d {order = array<i32: 1,0>} : tensor<128x64xbf16> -> tensor<64x128xbf16>
