// Reduce a row without holding all its logits across a block-wide barrier.
// Revisit the tiles in reverse order for the sparse pullback.
!columns = tensor<$BLOCKxi32>
!ptrs = tensor<$BLOCKx!tt.ptr<bf16>>
!logits = tensor<$BLOCKxbf16>
!values = tensor<$BLOCKxf32>
!mask = tensor<$BLOCKxi1>
module {
  tt.func public @sparse_loss(
      %input: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %targets: !tt.ptr<i64>, %cotangents: !tt.ptr<f32>,
      %losses: !tt.ptr<f32>, %grad: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %width = arith.constant $WIDTH : i64
    %widths = arith.constant dense<$WIDTH> : !columns
    %pad = arith.constant dense<0xFF80> : !logits
    %zero = arith.constant dense<0.0> : !values
    %one = arith.constant dense<1.0> : !values
    %min = arith.constant dense<0xFF7FFFFF> : !values
    %begin = arith.constant 0 : i32
    %step = arith.constant 1 : i32
    %tile = arith.constant $BLOCK : i32
    %tail = arith.constant $TAIL : i32
    %steps = arith.constant $STEPS : i32
    %first = arith.constant 0 : i64
    %last = arith.constant $LAST : i64
    %row = tt.get_program_id x : i32
    %r = arith.extui %row : i32 to i64
    %offset = arith.muli %r, %width : i64
    %base = tt.addptr %input, %offset : !tt.ptr<bf16>, i64
    %bases = tt.splat %base : !tt.ptr<bf16> -> !ptrs
    %lane = tt.make_range {start = 0 : i32, end = $BLOCK : i32} : !columns
    // Each lane accumulates a sum relative to its own running maximum.
    // The initial maximum lies below every finite BF16 value, so an
    // all-padding tile contributes zero without subtracting two infinities.
    %stats:2 = scf.for %i = %begin to %steps step %step
        iter_args(%m = %min, %s = %zero) -> (!values, !values) : i32 {
      %j = arith.subi %tail, %i : i32
      %start = arith.muli %j, %tile : i32
      %starts = tt.splat %start : i32 -> !columns
      %col = arith.addi %lane, %starts : !columns
      %valid = arith.cmpi slt, %col, %widths : !columns
      %ptr = tt.addptr %bases, %col : !ptrs, !columns
      %x = tt.load %ptr, %valid, %pad : !ptrs
      %z = arith.extf %x : !logits to !values
      %next_m = arith.maxnumf %m, %z : !values
      %d = arith.subf %z, %m : !values
      %delta = math.absf %d : !values
      %neg_delta = arith.negf %delta : !values
      %factor = math.exp %neg_delta : !values
      %larger = arith.cmpf ogt, %z, %m : !values
      %rescaled = arith.mulf %s, %factor : !values
      %raised = arith.addf %rescaled, %one : !values
      %added = arith.addf %s, %factor : !values
      %next_s = arith.select %larger, %raised, %added : !mask, !values
      scf.yield %next_m, %next_s : !values, !values
    }
    %peak = "tt.reduce"(%stats#0) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!values) -> f32
    %center = tt.splat %peak : f32 -> !values
    %shift = arith.subf %stats#0, %center : !values
    %rescale = math.exp %shift : !values
    %partials = arith.mulf %stats#1, %rescale : !values
    %total = "tt.reduce"(%partials) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!values) -> f32
    %log = math.log %total : f32

    // The separate bounds check can complete later. Clamp before narrowing.
    %label_ptr = tt.addptr %targets, %row : !tt.ptr<i64>, i32
    %raw = tt.load %label_ptr : !tt.ptr<i64>
    %upper = arith.minsi %raw, %last : i64
    %safe = arith.maxsi %upper, %first : i64
    %target = arith.trunci %safe : i64 to i32
    %target_ptr = tt.addptr %base, %target : !tt.ptr<bf16>, i32
    %label = tt.load %target_ptr : !tt.ptr<bf16>
    %y = arith.extf %label : bf16 to f32
    %t = arith.subf %y, %peak : f32
    %loss = arith.subf %t, %log : f32
    %out = tt.addptr %losses, %row : !tt.ptr<f32>, i32
    tt.store %out, %loss : !tt.ptr<f32>

    %weight_ptr = tt.addptr %cotangents, %row : !tt.ptr<f32>, i32
    %weight = tt.load %weight_ptr : !tt.ptr<f32>
    %scale = tt.splat %weight : f32 -> !values
    %norm = tt.splat %log : f32 -> !values
    %neg = arith.negf %scale : !values
    %target_col = tt.splat %target : i32 -> !columns
    %grad_base = tt.addptr %grad, %offset : !tt.ptr<bf16>, i64
    %grad_bases = tt.splat %grad_base : !tt.ptr<bf16> -> !ptrs
    scf.for %i = %begin to %steps step %step : i32 {
      %start = arith.muli %i, %tile : i32
      %starts = tt.splat %start : i32 -> !columns
      %col = arith.addi %lane, %starts : !columns
      %valid = arith.cmpi slt, %col, %widths : !columns
      %ptr = tt.addptr %bases, %col : !ptrs, !columns
      %x = tt.load %ptr, %valid, %pad : !ptrs
      %z = arith.extf %x : !logits to !values
      %shifted = arith.subf %z, %center : !values
      %logp = arith.subf %shifted, %norm : !values
      %p = math.exp %logp : !values
      %scaled = arith.mulf %p, %neg : !values
      %chosen = arith.cmpi eq, %col, %target_col : !columns
      %adjust = arith.select %chosen, %scale, %zero : !mask, !values
      %deriv = arith.addf %adjust, %scaled : !values
      %dz = arith.truncf %deriv : !values to !logits
      %grad_ptr = tt.addptr %grad_bases, %col : !ptrs, !columns
      // One program owns each row. Finish all reads, including the
      // selected scalar, before overwriting any part of the current tile.
      ttg.barrier local|global_read|global_write
      tt.store %grad_ptr, %dz, %valid : !ptrs
    }
    tt.return
  }
}
