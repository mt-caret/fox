// Each row is one block with an independent EDEN correction. All Quartet
// shapes are multiples of 128 by 128. There are 128 blocks in a tile.
!rows = tensor<128xi32>
!row = tensor<128xf32>
!bits = tensor<128xi32>
!cols = tensor<8xi32>
!mask = tensor<128x16xi1>
!pos = tensor<128x8xi32>
!tile = tensor<128x16xf32>
!words = tensor<128x8xi64>
!value = tensor<128x8xf32>
!in = tensor<128x8x!tt.ptr<i64>>
!codes = tensor<128x16xi8>
!out = tensor<128x8x!tt.ptr<i8>>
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
    %stride = arith.constant dense<8> : !rows
    %row = arith.muli %rows, %stride : !rows
    %r = tt.expand_dims %row {axis = 1 : i32} : !rows -> tensor<128x1xi32>
    %rt = tt.broadcast %r : tensor<128x1xi32> -> !pos
    %dc = tt.make_range {start = 0 : i32, end = 8 : i32} : !cols
    %c = tt.expand_dims %dc {axis = 0 : i32} : !cols -> tensor<1x8xi32>
    %ct = tt.broadcast %c : tensor<1x8xi32> -> !pos
    %offset = arith.addi %rt, %ct : !pos
    // The input is 16-byte aligned. Split each adjacent Float32 pair
    // in registers, preserving the original 16-column reduction order.
    %x64 = tt.bitcast %x : !tt.ptr<f32> -> !tt.ptr<i64>
    %xp = tt.splat %x64 : !tt.ptr<i64> -> !in
    %xs = tt.addptr %xp, %offset : !in, !pos
    %words = tt.load %xs : !in
    %shift = arith.constant dense<32> : !words
    %upper = arith.shrui %words, %shift : !words
    %even_bits = arith.trunci %words : !words to !pos
    %odd_bits = arith.trunci %upper : !words to !pos
    %left = tt.bitcast %even_bits : !pos -> !value
    %right = tt.bitcast %odd_bits : !pos -> !value
    %pair = tt.join %left, %right : !value -> tensor<128x8x2xf32>
    %input = tt.reshape %pair : tensor<128x8x2xf32> -> !tile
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

    // For levels 1 through 6, keep the exponent and leading fraction bit,
    // then subtract (127 - 1) * 2 to change the Float32 bias to E2M1.
    // Treat 0 and 0.5 separately. Encode both signs of zero as zero.
    %rawmag = tt.bitcast %level : !tile -> tensor<128x16xi32>
    %twenty_two = arith.constant dense<22> : tensor<128x16xi32>
    %exponent = arith.shrui %rawmag, %twenty_two : tensor<128x16xi32>
    %bias_delta = arith.constant dense<252> : tensor<128x16xi32>
    %highmag = arith.subi %exponent, %bias_delta : tensor<128x16xi32>
    %codes3 = arith.trunci %highmag : tensor<128x16xi32> to !codes
    %i0 = arith.constant dense<0> : !codes
    %i1 = arith.constant dense<1> : !codes
    %lowmag = arith.select %b0, %i1, %i0 : !mask, !codes
    %positive = arith.select %b1, %codes3, %lowmag : !mask, !codes
    %eight = arith.constant dense<8> : !codes
    %sign = arith.ori %positive, %eight : !codes
    %below = arith.cmpf olt, %rounded, %v0 : !tile
    %signed = arith.select %below, %sign, %positive : !mask, !codes

    // The low nibble represents the even column.
    %pairs = tt.reshape %signed : !codes -> tensor<128x8x2xi8>
    %even, %odd = tt.split %pairs : tensor<128x8x2xi8> -> tensor<128x8xi8>
    %four = arith.constant dense<4> : tensor<128x8xi8>
    %high = arith.shli %odd, %four : tensor<128x8xi8>
    %bytes = arith.ori %even, %high : tensor<128x8xi8>

    %vp = tt.splat %values : !tt.ptr<i8> -> !out
    %vs = tt.addptr %vp, %offset : !out, !pos
    tt.store %vs, %bytes : !out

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
