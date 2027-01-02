    // The derivative with respect to V is the identity.
    %vstart = arith.constant $QKEND : i32
    %amount = arith.constant $DEPTH : i32
    %block = arith.muli %group, %amount : i32
    %relative = arith.addi %vstart, %block : i32
    %absolute = arith.addi %base, %relative : i32
    %vbase = tt.splat %absolute : i32 -> !vindices
    %indices = tt.make_range {start = 0 : i32, end = $DEPTH : i32} : !vindices
    %offsets = arith.addi %vbase, %indices : !vindices
    %vin = tt.splat $VALUES : !tt.ptr<bf16> -> !vptrs
    %vout = tt.splat %out : !tt.ptr<bf16> -> !vptrs
    %src = tt.addptr %vin, %offsets : !vptrs, !vindices
    %dst = tt.addptr %vout, %offsets : !vptrs, !vindices
    %values = tt.load %src : !vptrs
    tt.store %dst, %values : !vptrs
