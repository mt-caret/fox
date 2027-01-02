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
