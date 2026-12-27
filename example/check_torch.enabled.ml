open! Core

let run ~check ~f = check "Torch" (Fox_torch.Pytorch.handle ~f)
