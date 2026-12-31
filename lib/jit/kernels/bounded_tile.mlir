      %start$ID = arith.muli $INDEX, %tile : i32
      %starts$ID = tt.splat %start$ID : i32 -> !columns
      %col$ID = arith.addi %lane, %starts$ID : !columns
      %valid$ID = arith.cmpi slt, %col$ID, %widths : !columns
      %ptr$ID = tt.addptr %bases, %col$ID : !ptrs, !columns
      %x$ID = tt.load %ptr$ID, %valid$ID, %pad : !ptrs
      $ADD_TILE
      %upper_x$ID = arith.minimumf %raw_x$ID, %hi : !values
      %value$ID = arith.maximumf %upper_x$ID, %lo : !values
      %num$ID = arith.mulf %value$ID, %limits : !values
      %sq$ID = arith.mulf %value$ID, %value$ID : !values
      %sum_sq$ID = arith.addf %sq$ID, %squares : !values
      %inverse$ID = math.rsqrt %sum_sq$ID : !values
      %bounded$ID = arith.mulf %num$ID, %inverse$ID : !values
      %rounded$ID = arith.truncf %bounded$ID : !values to !logits
      %guarded$ID = arith.select %valid$ID, %rounded$ID, %pad : !mask, !logits
      %z$ID = arith.extf %guarded$ID : !logits to !values
      $ADJUST_TILE
      $MASS = math.exp $SCORE : !values
