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
$E2M1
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
