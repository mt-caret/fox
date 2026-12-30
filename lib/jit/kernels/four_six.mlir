// One tile covers 128 independent blocks of 16 Bfloat16 values.
// The trailing dimension holds the six and four candidates respectively.
!rows = tensor<128xi32>
!row = tensor<128xf32>
!cols = tensor<16xi32>
!mask = tensor<128x16x2xi1>
!pos = tensor<128x16xi32>
!tile = tensor<128x16xf32>
!in = tensor<128x16x!tt.ptr<bf16>>
!out = tensor<128x16x!tt.ptr<i8>>
!scales = tensor<128x!tt.ptr<bf16>>
!pair = tensor<128x2xf32>
!candidates = tensor<128x16x2xf32>
module {
  tt.func public @four_six(
      %x: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %global: !tt.ptr<f32>,
      %values: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %scaling: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %tile = tt.get_program_id x : i32
    %height = arith.constant 128 : i32
    %start = arith.muli %tile, %height : i32
    %base = tt.splat %start : i32 -> !rows
    %dr = tt.make_range {start = 0 : i32, end = 128 : i32} : !rows
    %rows = arith.addi %base, %dr : !rows
    %stride = arith.constant dense<16> : !rows
    %row = arith.muli %rows, %stride : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<128x1xi32>
    %rt = tt.broadcast %r : tensor<128x1xi32> -> !pos
    %dc = tt.make_range {start = 0 : i32, end = 16 : i32} : !cols
    %c = tt.expand_dims %dc {axis = 0 : i32} : !cols -> tensor<1x16xi32>
    %ct = tt.broadcast %c : tensor<1x16xi32> -> !pos
    %offset = arith.addi %rt, %ct : !pos
    %xp = tt.splat %x : !tt.ptr<bf16> -> !in
    %xs = tt.addptr %xp, %offset : !in, !pos
    %loaded = tt.load %xs : !in
    %input = arith.extf %loaded : tensor<128x16xbf16> to !tile
    %abs = math.absf %input : !tile
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maximumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row

    // Try both limits against the same tensor-wide scale.
    %one_sixth = arith.constant dense<0x3E2AAAAB> : !row
    %one_fourth = arith.constant dense<0.25> : !row
    %six = arith.mulf %max, %one_sixth : !row
    %four = arith.mulf %max, %one_fourth : !row
    %limits = tt.join %six, %four : !row -> !pair
    %scale = tt.load %global : !tt.ptr<f32>
    %scales = tt.splat %scale : f32 -> !pair
    %normalized = arith.divf %limits, %scales : !pair
    // E4M3 rounds the 3 retained fraction bits to nearest, ties to even.
    // Limit the scale to 448, the largest finite value in E4M3FN.
    %ceiling = arith.constant dense<448.0> : !pair
    %bounded = arith.minimumf %normalized, %ceiling : !pair
    %raw = tt.bitcast %bounded : !pair -> tensor<128x2xi32>
    %shift = arith.constant dense<20> : tensor<128x2xi32>
    %last = arith.shrui %raw, %shift : tensor<128x2xi32>
    %one_bit = arith.constant dense<1> : tensor<128x2xi32>
    %odd = arith.andi %last, %one_bit : tensor<128x2xi32>
    %base_bias = arith.constant dense<524287> : tensor<128x2xi32>
    %bias = arith.addi %base_bias, %odd : tensor<128x2xi32>
    %biased = arith.addi %raw, %bias : tensor<128x2xi32>
    %keep = arith.constant dense<-1048576> : tensor<128x2xi32>
    %kept = arith.andi %biased, %keep : tensor<128x2xi32>
    %normal = tt.bitcast %kept : tensor<128x2xi32> -> !pair

    // Subnormal scales use fixed spacing 2^-9, the Float32 ULP at 2^14.
    %offset_e4 = arith.constant dense<16384.0> : !pair
    %stepped = arith.addf %bounded, %offset_e4 : !pair
    %subnormal = arith.subf %stepped, %offset_e4 : !pair
    %threshold = arith.constant dense<0.015625> : !pair
    %tiny = arith.cmpf olt, %bounded, %threshold : !pair
    %local = arith.select %tiny, %subnormal, %normal : tensor<128x2xi1>, !pair

    // Zero scales still reconstruct zero. Only adjust the division.
    %zero = arith.constant dense<0.0> : !pair
    %one = arith.constant dense<1.0> : !pair
    %empty = arith.cmpf oeq, %local, %zero : !pair
    %safe = arith.select %empty, %one, %local : tensor<128x2xi1>, !pair
    %divisor = arith.mulf %safe, %scales : !pair
    %column = tt.expand_dims %divisor {axis = 1 : i32} : !pair -> tensor<128x1x2xf32>
    %expanded = tt.broadcast %column : tensor<128x1x2xf32> -> !candidates
    %both = tt.join %input, %input : !tile -> !candidates
    %unit = arith.divf %both, %expanded : !candidates
    %mag = math.absf %unit : !candidates

    // Positive E2M1 midpoints. Alternate > and >= for ties to even.
    %t0 = arith.constant dense<0.25> : !candidates
    %t1 = arith.constant dense<0.75> : !candidates
    %t2 = arith.constant dense<1.25> : !candidates
    %t3 = arith.constant dense<1.75> : !candidates
    %t4 = arith.constant dense<2.5> : !candidates
    %t5 = arith.constant dense<3.5> : !candidates
    %t6 = arith.constant dense<5.0> : !candidates
    %b0 = arith.cmpf ogt, %mag, %t0 : !candidates
    %b1 = arith.cmpf oge, %mag, %t1 : !candidates
    %b2 = arith.cmpf ogt, %mag, %t2 : !candidates
    %b3 = arith.cmpf oge, %mag, %t3 : !candidates
    %b4 = arith.cmpf ogt, %mag, %t4 : !candidates
    %b5 = arith.cmpf oge, %mag, %t5 : !candidates
    %b6 = arith.cmpf ogt, %mag, %t6 : !candidates
    %v0 = arith.constant dense<0.0> : !candidates
    %v1 = arith.constant dense<0.5> : !candidates
    %v2 = arith.constant dense<1.0> : !candidates
    %v3 = arith.constant dense<1.5> : !candidates
    %v4 = arith.constant dense<2.0> : !candidates
    %v5 = arith.constant dense<3.0> : !candidates
    %v6 = arith.constant dense<4.0> : !candidates
    %v7 = arith.constant dense<6.0> : !candidates
    %l0 = arith.select %b0, %v1, %v0 : !mask, !candidates
    %l1 = arith.select %b2, %v3, %v2 : !mask, !candidates
    %l2 = arith.select %b4, %v5, %v4 : !mask, !candidates
    %l3 = arith.select %b6, %v7, %v6 : !mask, !candidates
    %lo = arith.select %b1, %l1, %l0 : !mask, !candidates
    %hi = arith.select %b5, %l3, %l2 : !mask, !candidates
    %level = arith.select %b3, %hi, %lo : !mask, !candidates
    %negative = arith.cmpf olt, %unit, %v0 : !candidates
    %neg = arith.negf %level : !candidates
    %rounded = arith.select %negative, %neg, %level : !mask, !candidates

    // Sum squared reconstruction error in Float32 for each candidate.
    %reconstruction = arith.mulf %local, %scales : !pair
    %recon_col = tt.expand_dims %reconstruction {axis = 1 : i32} : !pair -> tensor<128x1x2xf32>
    %recon = tt.broadcast %recon_col : tensor<128x1x2xf32> -> !candidates
    %recovered = arith.mulf %rounded, %recon : !candidates
    %error = arith.subf %both, %recovered : !candidates
    %squared = arith.mulf %error, %error : !candidates
    %sums = "tt.reduce"(%squared) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!candidates) -> !pair

    // Prefer six on a tie. Use the same decision for the scale and all 16 values.
    %e6, %e4 = tt.split %sums : !pair -> !row
    %use_four = arith.cmpf olt, %e4, %e6 : !row
    %s6, %s4 = tt.split %local : !pair -> !row
    %selected_scale = arith.select %use_four, %s4, %s6 : tensor<128xi1>, !row
    %sp = tt.splat %scaling : !tt.ptr<bf16> -> !scales
    %ss = tt.addptr %sp, %rows : !scales, !rows
    %stored_scale = arith.truncf %selected_scale : !row to tensor<128xbf16>
    tt.store %ss, %stored_scale : !scales

    %v6s, %v4s = tt.split %rounded : !candidates -> !tile
    %col = tt.expand_dims %use_four {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
    %mask = tt.broadcast %col : tensor<128x1xi1> -> tensor<128x16xi1>
    %selected = arith.select %mask, %v4s, %v6s : tensor<128x16xi1>, !tile
    %doubled = arith.addf %selected, %selected : !tile
    %codes = arith.fptosi %doubled : !tile to tensor<128x16xi8>
    %vp = tt.splat %values : !tt.ptr<i8> -> !out
    %vs = tt.addptr %vp, %offset : !out, !pos
    tt.store %vs, %codes : !out
    tt.return
  }
}
