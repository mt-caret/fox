// Reduce a row without holding all its logits across a block-wide barrier.
// Revisit the tiles in reverse order for the sparse pullback.
!columns = tensor<$BLOCKxi32>
!ptrs = tensor<$BLOCKx!tt.ptr<bf16>>
!logits = tensor<$BLOCKxbf16>
!values = tensor<$BLOCKxf32>
!offset_ptrs = tensor<$BLOCKx!tt.ptr<f32>>
!mask = tensor<$BLOCKxi1>
module {
  tt.func public @sparse_loss(
      %input: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %targets: !tt.ptr<i64>, %cotangents: !tt.ptr<f32>,
      $EXTRA_PARAMETERS
      %losses: !tt.ptr<f32>, %grad: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    // 2^63 is safe to square in Float32. For a bound at most 20, a larger
    // magnitude already rounds to the signed limit with a zero slope.
    %safe_max = arith.constant 0x5F000000 : f32
    %safe_min = arith.constant 0xDF000000 : f32
    %hi = tt.splat %safe_max : f32 -> !values
    %lo = tt.splat %safe_min : f32 -> !values
    %limit = arith.constant $LIMIT : f32
    %squared = arith.mulf %limit, %limit : f32
    %limits = tt.splat %limit : f32 -> !values
    %squares = tt.splat %squared : f32 -> !values
    %width = arith.constant $WIDTH : i64
    %widths = arith.constant dense<$WIDTH> : !columns
    %pad = arith.constant dense<0xFF80> : !logits
    %zero = arith.constant dense<0.0> : !values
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
    $SETUP
    %partials = scf.for %i = %begin to %steps step %step
        iter_args(%s = %zero) -> (!values) : i32 {
      %j = arith.subi %tail, %i : i32
      %start = arith.muli %j, %tile : i32
      %starts = tt.splat %start : i32 -> !columns
      %col = arith.addi %lane, %starts : !columns
      %valid = arith.cmpi slt, %col, %widths : !columns
      %ptr = tt.addptr %bases, %col : !ptrs, !columns
      %x = tt.load %ptr, %valid, %pad : !ptrs
      %raw_x = arith.extf %x : !logits to !values
      %upper_x = arith.minimumf %raw_x, %hi : !values
      %value = arith.maximumf %upper_x, %lo : !values
      %num = arith.mulf %value, %limits : !values
      %sq = arith.mulf %value, %value : !values
      %sum_sq = arith.addf %sq, %squares : !values
      %inverse = math.rsqrt %sum_sq : !values
      %bounded = arith.mulf %num, %inverse : !values
      %rounded = arith.truncf %bounded : !values to !logits
      %guarded = arith.select %valid, %rounded, %pad : !mask, !logits
      %z = arith.extf %guarded : !logits to !values
      $ADJUST_TILE
      %probability = math.exp $SCORE : !values
      %next_s = arith.addf %s, %probability : !values
      scf.yield %next_s : !values
    }
    %total = "tt.reduce"(%partials) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (!values) -> f32
    %log = math.log %total : f32

    // Each selected class shares the same log normalizer. Read all selected
    // scalars before reusing a private projection for the gradient.
    %labels = arith.constant $LABELS : i64
    %one = arith.constant 1 : i64
    %origin = arith.muli %r, %labels : i64
    %none = arith.constant 0.0 : f32
    %sum = scf.for %j = %first to %labels step %one
        iter_args(%acc = %none) -> (f32) : i64 {
      %index = arith.addi %origin, %j : i64
      // The separate bounds check can complete later. Clamp before narrowing.
      %label_ptr = tt.addptr %targets, %index : !tt.ptr<i64>, i64
      %raw = tt.load %label_ptr : !tt.ptr<i64>
      %upper = arith.minsi %raw, %last : i64
      %safe = arith.maxsi %upper, %first : i64
      %target = arith.trunci %safe : i64 to i32
      %target_ptr = tt.addptr %base, %target : !tt.ptr<bf16>, i32
      %label = tt.load %target_ptr : !tt.ptr<bf16>
      %raw_y = arith.extf %label : bf16 to f32
      %upper_y = arith.minimumf %raw_y, %safe_max : f32
      %value_y = arith.maximumf %upper_y, %safe_min : f32
      %target_num = arith.mulf %value_y, %limit : f32
      %target_sq = arith.mulf %value_y, %value_y : f32
      %target_sum = arith.addf %target_sq, %squared : f32
      %target_inv = math.rsqrt %target_sum : f32
      %target_bound = arith.mulf %target_num, %target_inv : f32
      %target_round = arith.truncf %target_bound : f32 to bf16
      %y = arith.extf %target_round : bf16 to f32
      $ADJUST_LABEL
      %loss = arith.subf $LABEL_SCORE, %log : f32
      %out = tt.addptr %losses, %index : !tt.ptr<f32>, i64
      tt.store %out, %loss : !tt.ptr<f32>

      %weight_ptr = tt.addptr %cotangents, %index : !tt.ptr<f32>, i64
      %weight = tt.load %weight_ptr : !tt.ptr<f32>
      %next = arith.addf %acc, %weight : f32
      scf.yield %next : f32
    }
    %scale = tt.splat %sum : f32 -> !values
    %unit = arith.constant 1.0 : f32
    %inv = arith.divf %unit, %total : f32
    %norm = tt.splat %inv : f32 -> !values
    %neg = arith.negf %scale : !values
    %grad_base = tt.addptr %grad, %offset : !tt.ptr<bf16>, i64
    %grad_bases = tt.splat %grad_base : !tt.ptr<bf16> -> !ptrs
    ttg.barrier local|global_read|global_write
    scf.for %i = %begin to %steps step %step : i32 {
      %start = arith.muli %i, %tile : i32
      %starts = tt.splat %start : i32 -> !columns
      %col = arith.addi %lane, %starts : !columns
      %valid = arith.cmpi slt, %col, %widths : !columns
      %ptr = tt.addptr %bases, %col : !ptrs, !columns
      %x = tt.load %ptr, %valid, %pad : !ptrs
      %raw_x = arith.extf %x : !logits to !values
      %upper_x = arith.minimumf %raw_x, %hi : !values
      %value = arith.maximumf %upper_x, %lo : !values
      %num = arith.mulf %value, %limits : !values
      %sq = arith.mulf %value, %value : !values
      %sum_sq = arith.addf %sq, %squares : !values
      %inverse = math.rsqrt %sum_sq : !values
      %bounded = arith.mulf %num, %inverse : !values
      %rounded = arith.truncf %bounded : !values to !logits
      %guarded = arith.select %valid, %rounded, %pad : !mask, !logits
      %z = arith.extf %guarded : !logits to !values
      $ADJUST_TILE
      %exp = math.exp $SCORE : !values
      %p = arith.mulf %exp, %norm : !values
      %scaled = arith.mulf %p, %neg : !values
      // Sum repeated classes in Float32 before rounding their common gradient.
      %adjust = scf.for %j = %first to %labels step %one
          iter_args(%acc = %zero) -> (!values) : i64 {
        %index = arith.addi %origin, %j : i64
        %label_ptr = tt.addptr %targets, %index : !tt.ptr<i64>, i64
        %raw = tt.load %label_ptr : !tt.ptr<i64>
        %upper = arith.minsi %raw, %last : i64
        %safe = arith.maxsi %upper, %first : i64
        %target = arith.trunci %safe : i64 to i32
        %target_col = tt.splat %target : i32 -> !columns
        %weight_ptr = tt.addptr %cotangents, %index : !tt.ptr<f32>, i64
        %weight = tt.load %weight_ptr : !tt.ptr<f32>
        %amount = tt.splat %weight : f32 -> !values
        %chosen = arith.cmpi eq, %col, %target_col : !columns
        %part = arith.select %chosen, %amount, %zero : !mask, !values
        %next = arith.addf %acc, %part : !values
        scf.yield %next : !values
      }
      %deriv = arith.addf %adjust, %scaled : !values
      // The cotangent crosses two Bfloat16 boundaries, one on each
      // side of the derivative of the smooth cap.
      %upstream = arith.truncf %deriv : !values to !logits
      %incoming = arith.extf %upstream : !logits to !values
      %fraction = arith.mulf %limits, %inverse : !values
      %fraction2 = arith.mulf %fraction, %fraction : !values
      %slope = arith.mulf %fraction2, %fraction : !values
      %weighted = arith.mulf %slope, %incoming : !values
      %dz = arith.truncf %weighted : !values to !logits
      %grad_ptr = tt.addptr %grad_bases, %col : !ptrs, !columns
      // One program owns each row. Finish all reads, including the
      // selected scalar, before overwriting any part of the current tile.
      tt.store %grad_ptr, %dz, %valid : !ptrs
    }
    tt.return
  }
}
