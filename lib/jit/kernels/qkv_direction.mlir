    %dptrs = tt.splat %direction : !tt.ptr<bf16> -> !ptrs
    %dp = tt.addptr %dptrs, %lo : !ptrs, !offsets
    %dq = tt.addptr %dptrs, %hi : !ptrs, !offsets
    %dre = tt.load %dp : !ptrs
    %dim = tt.load %dq : !ptrs
    %dx = arith.extf %dre : !bits to !tile
    %dy = arith.extf %dim : !bits to !tile
