open! Fox_core

module Layer : sig
  type t =
    { weights : Value.t [@shape [ inputs; outputs ]]
    ; bias : Value.t [@shape [ outputs ]]
    }
  [@@deriving_inline fox]

  include sig
    [@@@ocaml.warning "-32"]

    val fox_spec : t Fox.Spec.t

    include Fox_core.Treeable.S with type t := t
  end
  [@@ocaml.doc "@inline"]

  [@@@end]
end = struct
  type t =
    { weights : Value.t [@shape [ inputs; outputs ]]
    ; bias : Value.t [@shape [ outputs ]]
    }
  [@@deriving_inline fox]

  include struct
    [@@@ocaml.warning "-60"]

    let _ = fun (_ : t) -> ()

    let fox_spec : t Fox.Spec.t =
      let spec_weights = Fox.Spec.tensor [ Fox.Dim.Var "inputs"; Fox.Dim.Var "outputs" ]
      and spec_bias = Fox.Spec.tensor [ Fox.Dim.Var "outputs" ] in
      let module T = struct
        type nonrec t = t

        let tree_of_t (x : t) =
          Fox.Spec.node
            [ "weights", Fox.Spec.tree_of_t spec_weights x.weights
            ; "bias", Fox.Spec.tree_of_t spec_bias x.bias
            ]
        ;;

        let _ = tree_of_t

        let t_of_tree tree : t =
          { weights = Fox.Spec.field spec_weights tree "weights"
          ; bias = Fox.Spec.field spec_bias tree "bias"
          }
        ;;

        let _ = t_of_tree
      end
      in
      Fox.Spec.tree
        ~schema:
          (Fox.Spec.Schema.Node
             [ "weights", Fox.Spec.schema spec_weights
             ; "bias", Fox.Spec.schema spec_bias
             ])
        (module T)
    ;;

    let _ = fox_spec
    let tree_of_t x = Fox.Spec.tree_of_t fox_spec x
    let _ = tree_of_t
    let t_of_tree tree = Fox.Spec.t_of_tree fox_spec tree
    let _ = t_of_tree
  end [@@ocaml.doc "@inline"]

  [@@@end]
end
