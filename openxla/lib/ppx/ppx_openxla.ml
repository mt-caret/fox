open! Base
open Ppxlib

(* The upstream generator emits a placeholder for bytecode. Both runtimes use the same C
   ABI for up to five ordinary OCaml values. Reject signatures outside that subset before
   sharing a primitive between the two runtimes. *)
let check_signature ty =
  let arity = ref 0 in
  let check =
    object
      inherit Ast_traverse.iter as super

      method! core_type t =
        (match t.ptyp_desc with
         | Ptyp_arrow _ ->
           Int.incr arity;
           if !arity > 5
           then
             Location.raise_errorf
               ~loc:t.ptyp_loc
               "Bytecode stubs take at most five arguments"
         | Ptyp_constr _ | Ptyp_var _ | Ptyp_tuple _ -> ()
         | _ -> Location.raise_errorf ~loc:t.ptyp_loc "Expected a boxed OCaml value");
        super#core_type t

      method! attribute attr =
        match attr.attr_name.txt with
        | "untagged" | "unboxed" ->
          Location.raise_errorf
            ~loc:attr.attr_loc
            "Use a boxed value for bytecode compatibility"
        | _ -> super#attribute attr
    end
  in
  check#core_type ty
;;

let boxed_primitives =
  object
    inherit Ast_traverse.map as super

    method! value_description decl =
      match decl.pval_prim with
      | [ "PPX_C_BINDINGS_DOES_NOT_SUPPORT_BYTE_CODE"; name ] ->
        check_signature decl.pval_type;
        { decl with pval_prim = [ name ] }
      | _ -> super#value_description decl
  end
;;

let () =
  Driver.register_transformation "ppx_openxla" ~impl:(fun ast ->
    Ppx_c_bindings_common.ml_generator_impl ast |> boxed_primitives#structure)
;;
