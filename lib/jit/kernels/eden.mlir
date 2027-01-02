// Each row is one block with an independent EDEN correction. All Quartet
// shapes are multiples of 128 by 128.
!rows = tensor<$BLOCKSxi32>
!row = tensor<$BLOCKSxf32>
!bits = tensor<$BLOCKSxi32>
!cols = tensor<8xi32>
!mask = tensor<$BLOCKSx16xi1>
!pos = tensor<$BLOCKSx8xi32>
!tile = tensor<$BLOCKSx16xf32>
!words = tensor<$BLOCKSx8xi64>
!value = tensor<$BLOCKSx8xf32>
!in = tensor<$BLOCKSx8x!tt.ptr<i64>>
!codes = tensor<$BLOCKSx16xi8>
!out = tensor<$BLOCKSx8x!tt.ptr<i8>>
!scales = tensor<$BLOCKSx!tt.ptr<bf16>>
module {
$LOAD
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
    %divisor = arith.select %empty, %one, %scale : tensor<$BLOCKSxi1>, !row
    %column = tt.expand_dims %divisor {axis = 1 : i32} : !row -> tensor<$BLOCKSx1xf32>
    %expanded = tt.broadcast %column : tensor<$BLOCKSx1xf32> -> !tile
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
    %safe = arith.select %skip, %one, %inner : tensor<$BLOCKSxi1>, !row
    %ratio = arith.divf %length, %safe : !row
    %adjusted = arith.mulf %scale, %ratio : !row
    %value = arith.select %skip, %scale, %adjusted : tensor<$BLOCKSxi1>, !row
    %bf = arith.truncf %value : !row to tensor<$BLOCKSxbf16>
    %sp = tt.splat %corrected : !tt.ptr<bf16> -> !scales
    %ss = tt.addptr %sp, %rows : !scales, !rows
    tt.store %ss, %bf : !scales
    tt.return
  }
}
