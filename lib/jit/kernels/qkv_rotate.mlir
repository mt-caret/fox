    %uc = arith.mulf $REAL, %cos : !tile
    %us = arith.mulf $REAL, %sin : !tile
    %vc = arith.mulf $IMAG, %cos : !tile
    %vs = arith.mulf $IMAG, %sin : !tile
    %a = arith.subf %uc, %vs : !tile
    %b = arith.addf %us, %vc : !tile
    %left = arith.mulf %a, %factor : !tile
    %right = arith.mulf %b, %factor : !tile
