// Each row is one block with an independent EDEN correction. All Quartet
// shapes are multiples of 128 by 128. There are 128 blocks in a tile.
!rows = tensor<128xi32>
!row = tensor<128xf32>
!bits = tensor<128xi32>
!cols = tensor<16xi32>
!mask = tensor<128x16xi1>
!pos = tensor<128x16xi32>
!tile = tensor<128x16xf32>
!in = tensor<128x16x!tt.ptr<f32>>
!out = tensor<128x16x!tt.ptr<i8>>
!scales = tensor<128x!tt.ptr<bf16>>
module {
  tt.func public @eden(
      %x: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %values: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %corrected: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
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
    %xp = tt.splat %x : !tt.ptr<f32> -> !in
    %xs = tt.addptr %xp, %offset : !in, !pos
    %input = tt.load %xs : !in
    %abs = math.absf %input : !tile
    %max = "tt.reduce"(%abs) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maximumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row

    // Keep four mantissa bits of the normalized maximum.
    %factor = arith.constant dense<0x3E28A3D7> : !row
    %peak = arith.mulf %max, %factor : !row
    %raw = tt.bitcast %peak : !row -> !bits
    %keep = arith.constant dense<-524288> : !bits
    %truncated = arith.andi %raw, %keep : !bits
    %scale = tt.bitcast %truncated : !bits -> !row
    %zero = arith.constant dense<0.0> : !row
    %one = arith.constant dense<1.0> : !row
    %empty = arith.cmpf oeq, %scale, %zero : !row
    %divisor = arith.select %empty, %one, %scale : tensor<128xi1>, !row
    %column = tt.expand_dims %divisor {axis = 1 : i32} : !row -> tensor<128x1xf32>
    %expanded = tt.broadcast %column : tensor<128x1xf32> -> !tile
    %unit = arith.divf %input, %expanded : !tile
    %mag = math.absf %unit : !tile

    // Positive E2M1 midpoints. Alternate > and >= for ties to even.
    %t0 = arith.constant dense<0.25> : !tile
    %t1 = arith.constant dense<0.75> : !tile
    %t2 = arith.constant dense<1.25> : !tile
    %t3 = arith.constant dense<1.75> : !tile
    %t4 = arith.constant dense<2.5> : !tile
    %t5 = arith.constant dense<3.5> : !tile
    %t6 = arith.constant dense<5.0> : !tile
    %b0 = arith.cmpf ogt, %mag, %t0 : !tile
    %b1 = arith.cmpf oge, %mag, %t1 : !tile
    %b2 = arith.cmpf ogt, %mag, %t2 : !tile
    %b3 = arith.cmpf oge, %mag, %t3 : !tile
    %b4 = arith.cmpf ogt, %mag, %t4 : !tile
    %b5 = arith.cmpf oge, %mag, %t5 : !tile
    %b6 = arith.cmpf ogt, %mag, %t6 : !tile
    %v0 = arith.constant dense<0.0> : !tile
    %v1 = arith.constant dense<0.5> : !tile
    %v2 = arith.constant dense<1.0> : !tile
    %v3 = arith.constant dense<1.5> : !tile
    %v4 = arith.constant dense<2.0> : !tile
    %v5 = arith.constant dense<3.0> : !tile
    %v6 = arith.constant dense<4.0> : !tile
    %v7 = arith.constant dense<6.0> : !tile
    %l0 = arith.select %b0, %v1, %v0 : !mask, !tile
    %l1 = arith.select %b2, %v3, %v2 : !mask, !tile
    %l2 = arith.select %b4, %v5, %v4 : !mask, !tile
    %l3 = arith.select %b6, %v7, %v6 : !mask, !tile
    %lo = arith.select %b1, %l1, %l0 : !mask, !tile
    %hi = arith.select %b5, %l3, %l2 : !mask, !tile
    %level = arith.select %b3, %hi, %lo : !mask, !tile
    %negative = arith.cmpf olt, %unit, %v0 : !tile
    %neg = arith.negf %level : !tile
    %rounded = arith.select %negative, %neg, %level : !mask, !tile

    // Each rounded value is an exact half-integer from -6 to 6. Store its
    // double in a byte until XLA packs the scales and operands for cuDNN.
    %doubled = arith.addf %rounded, %rounded : !tile
    %codes = arith.fptosi %doubled : !tile to tensor<128x16xi8>
    %vp = tt.splat %values : !tt.ptr<i8> -> !out
    %vs = tt.addptr %vp, %offset : !out, !pos
    tt.store %vs, %codes : !out

    %xx = arith.mulf %unit, %unit : !tile
    %xy = arith.mulf %unit, %rounded : !tile
    %length = "tt.reduce"(%xx) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %inner = "tt.reduce"(%xy) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!tile) -> !row
    %skip = arith.cmpf oeq, %inner, %zero : !row
    %safe = arith.select %skip, %one, %inner : tensor<128xi1>, !row
    %ratio = arith.divf %length, %safe : !row
    %adjusted = arith.mulf %scale, %ratio : !row
    %value = arith.select %skip, %scale, %adjusted : tensor<128xi1>, !row
    %bf = arith.truncf %value : !row to tensor<128xbf16>
    %sp = tt.splat %corrected : !tt.ptr<bf16> -> !scales
    %ss = tt.addptr %sp, %rows : !scales, !rows
    tt.store %ss, %bf : !scales
    tt.return
  }
}
