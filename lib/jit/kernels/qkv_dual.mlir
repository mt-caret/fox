// For each 32-token tile and head, postprocess the cuDNN cotangent and
// feed both FP8 GEMMs plus the unscaled bias gradient. A program for V
// has no rotary work. Each 16-lane group processes one Q or K row.
!row = tensor<32xf32>
!rows = tensor<32xi32>
!columns = tensor<$Kxi32>
!table_ptr = tensor<32x$Kx!tt.ptr<f32>>
!tile = tensor<32x$Kxf32>
!bits = tensor<32x$Kxbf16>
!ptrs = tensor<32x$Kx!tt.ptr<bf16>>
!offsets = tensor<32x$Kxi32>
!bytes = tensor<32x$Kxi8>
!out_ptr = tensor<32x$Kx!tt.ptr<i8>>
!v_ptr = tensor<$Kx32x!tt.ptr<i8>>
!partial = tensor<$Kxf32>
!sum_ptr = tensor<$Kx!tt.ptr<f32>>
!v = tensor<$Kx32xi8>
!vidx = tensor<$Kx32xi32>

module {
  tt.func public @qkv_dual(
      %input: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %cosine: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %sine: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %direction: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %grad_scale: !tt.ptr<f32>,
      %horizontal: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %vertical: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %sums: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %head = tt.get_program_id x : i32
    %block = tt.get_program_id y : i32
    %stride = arith.constant $STRIDE : i32
    %head_size = arith.constant $DEPTH : i32
    %offset = arith.muli %head, %head_size : i32
    %height = arith.constant 32 : i32
    %qk = arith.constant $QK : i32
    %h = arith.constant $HEADS : i32
    %is_qk = arith.cmpi slt, %head, %qk : i32
    %q = arith.cmpi slt, %head, %h : i32
    %lo_row = arith.muli %block, %height : i32
    %lo_rows = tt.splat %lo_row : i32 -> !rows
    %ix = tt.make_range {start = 0 : i32, end = 32 : i32} : !rows
    %tokens = arith.addi %lo_rows, %ix : !rows
    %col0 = tt.splat %offset : i32 -> !columns
    %lane = tt.make_range {start = 0 : i32, end = $K : i32} : !columns
    %cols = arith.addi %col0, %lane : !columns
    %steps = arith.constant dense<$STRIDE> : !rows
    %rs = arith.muli %tokens, %steps : !rows
    %rs1 = tt.expand_dims %rs {axis = 1 : i32} : !rows -> tensor<32x1xi32>
    %cs1 = tt.expand_dims %cols {axis = 0 : i32} : !columns -> tensor<1x$Kxi32>
    %rs2 = tt.broadcast %rs1 : tensor<32x1xi32> -> !offsets
    %cs2 = tt.broadcast %cs1 : tensor<1x$Kxi32> -> !offsets
    %lo = arith.addi %rs2, %cs2 : !offsets
    %step = arith.constant dense<$K> : !offsets
    %hi = arith.addi %lo, %step : !offsets
    $LOAD
    %result:2 = scf.if %is_qk -> (!bits, !bits) {
      %qscale = arith.constant $SCALE : f32
      %one = arith.constant 1.0 : f32
      %alpha = arith.select %q, %qscale, %one : f32
      %factor = tt.splat %alpha : f32 -> !tile
      %time = arith.constant dense<$TIME> : !rows
      %pos = arith.remui %tokens, %time : !rows
      %width = arith.constant dense<$K> : !rows
      %trig = arith.muli %pos, %width : !rows
      %tr = tt.expand_dims %trig {axis = 1 : i32} : !rows -> tensor<32x1xi32>
      %tc = tt.expand_dims %lane {axis = 0 : i32} : !columns -> tensor<1x$Kxi32>
      %tr1 = tt.broadcast %tr : tensor<32x1xi32> -> !offsets
      %tc1 = tt.broadcast %tc : tensor<1x$Kxi32> -> !offsets
      %t = arith.addi %tr1, %tc1 : !offsets
      %cs = tt.splat %cosine : !tt.ptr<f32> -> !table_ptr
      %cp = tt.addptr %cs, %t : !table_ptr, !offsets
      %cos = tt.load %cp : !table_ptr
      %ss = tt.splat %sine : !tt.ptr<f32> -> !table_ptr
      %sp = tt.addptr %ss, %t : !table_ptr, !offsets
      %sin = tt.load %sp : !table_ptr
      $PROJECT
      scf.yield %result0, %result1 : !bits, !bits
    } else {
      scf.yield %dre, %dim : !bits, !bits
    }
    %scale = tt.load %grad_scale : !tt.ptr<f32>
    %gain = tt.splat %scale : f32 -> !tile
    %limlo = arith.constant dense<-448.0> : !tile
    %limhi = arith.constant dense<448.0> : !tile
    %hb = tt.splat %horizontal : !tt.ptr<i8> -> !out_ptr
    %vb = tt.splat %vertical : !tt.ptr<i8> -> !v_ptr
    %sb = tt.splat %sums : !tt.ptr<f32> -> !sum_ptr
    %si = arith.muli %block, %stride : i32
    %si1 = tt.splat %si : i32 -> !columns
    %vt = tt.expand_dims %tokens {axis = 0 : i32} : !rows -> tensor<1x32xi32>
    %vt1 = tt.broadcast %vt : tensor<1x32xi32> -> !vidx
    %vc = arith.constant dense<$N> : !columns
    %add_col = arith.constant dense<$K> : !columns
    %cols1 = arith.addi %cols, %add_col : !columns
    $STORE
    tt.return
  }
}
