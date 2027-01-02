// Each program owns R complete rows of width W. C is W rounded up to a
// power of two. Lanes [W, C) are masked at every load and store.
!row = tensor<$Rxf32>
!column = tensor<$Cxf32>
!tile = tensor<$Rx$Cxf32>
!half_tile = tensor<$Rx$Cxbf16>
!rows = tensor<$Rxi32>
!columns = tensor<$Cxi32>
!offsets = tensor<$Rx$Cxi32>
!valid = tensor<$Cxi1>
!mask = tensor<$Rx$Cxi1>
!row_ptrs = tensor<$Rx!tt.ptr<f32>>
!column_ptrs = tensor<$Cx!tt.ptr<f32>>
!input_tile = tensor<$Rx$Cx$TYPE>
!tile_ptrs = tensor<$Rx$Cx!tt.ptr<$TYPE>>
!half_ptrs = tensor<$Rx$Cx!tt.ptr<bf16>>
