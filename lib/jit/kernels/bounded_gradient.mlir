      %p$ID = arith.mulf $MASS, %norm : !values
      %scaled$ID = arith.mulf %p$ID, %neg : !values
      // Sum repeated classes in Float32 before rounding their common gradient.
      %adjust$ID = scf.for %j$ID = %first to %labels step %one
          iter_args(%acc$ID = %zero) -> (!values) : i64 {
        %index$ID = arith.addi %origin, %j$ID : i64
        %label_ptr$ID = tt.addptr %targets, %index$ID : !tt.ptr<i64>, i64
        %raw$ID = tt.load %label_ptr$ID : !tt.ptr<i64>
        %upper$ID = arith.minsi %raw$ID, %last : i64
        %safe$ID = arith.maxsi %upper$ID, %first : i64
        %target$ID = arith.trunci %safe$ID : i64 to i32
        %target_col$ID = tt.splat %target$ID : i32 -> !columns
        %weight_ptr$ID = tt.addptr %cotangents, %index$ID : !tt.ptr<f32>, i64
        %weight$ID = tt.load %weight_ptr$ID : !tt.ptr<f32>
        %amount$ID = tt.splat %weight$ID : f32 -> !values
        %chosen$ID = arith.cmpi eq, %col$ID, %target_col$ID : !columns
        %part$ID = arith.select %chosen$ID, %amount$ID, %zero : !mask, !values
        %next$ID = arith.addf %acc$ID, %part$ID : !values
        scf.yield %next$ID : !values
      }
      %deriv$ID = arith.addf %adjust$ID, %scaled$ID : !values
      // The cotangent crosses two Bfloat16 boundaries, one on each
      // side of the derivative of the smooth cap.
      %upstream$ID = arith.truncf %deriv$ID : !values to !logits
      %incoming$ID = arith.extf %upstream$ID : !logits to !values
      %fraction$ID = arith.mulf %limits, %inverse$ID : !values
      %fraction2$ID = arith.mulf %fraction$ID, %fraction$ID : !values
      %slope$ID = arith.mulf %fraction2$ID, %fraction$ID : !values
      %weighted$ID = arith.mulf %slope$ID, %incoming$ID : !values
      %dz$ID = arith.truncf %weighted$ID : !values to !logits
      %grad_ptr$ID = tt.addptr %grad_bases, %col$ID : !ptrs, !columns
      // One program owns each row. Finish all reads, including the
      // selected scalar, before overwriting any part of the current tile.
      tt.store %grad_ptr$ID, %dz$ID, %valid$ID : !ptrs
