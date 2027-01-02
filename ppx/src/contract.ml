open Ppxlib
open Ast_builder.Default

let error ~loc fmt = Location.raise_errorf ~loc ("ppx_fox: " ^^ fmt)

let expression_attribute name context =
  Attribute.declare name context Ast_pattern.(single_expr_payload __) Fun.id
;;

let shape = expression_attribute "fox.shape" Attribute.Context.core_type
let field_shape = expression_attribute "fox.shape" Attribute.Context.label_declaration
let override = expression_attribute "fox.@spec" Attribute.Context.core_type
let field_override = expression_attribute "fox.@spec" Attribute.Context.label_declaration

(* The runtime checks and the type declarations used for signature matching share a
   parser. In particular, keep the order of operands, axes and requirements. *)
type dimension =
  | Const of int
  | Var of string loc
  | Binary of string * dimension * dimension

let rec dimension expr =
  let loc = expr.pexp_loc in
  match expr.pexp_desc with
  | Pexp_constant (Pconst_integer (s, None)) ->
    (match int_of_string_opt s with
     | Some n when n >= 0 -> Const n
     | _ -> error ~loc "expected a nonnegative dimension fitting in an int")
  | Pexp_ident { txt = Lident name; _ } -> Var (Located.mk ~loc name)
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }
      , [ (Nolabel, l); (Nolabel, r) ] ) ->
    let ctor =
      match op with
      | "+" -> "Add"
      | "-" -> "Sub"
      | "*" -> "Mul"
      | "/" -> "Div"
      | "mod" -> "Mod"
      | _ -> error ~loc "unsupported shape operator %s" op
    in
    Binary (ctor, dimension l, dimension r)
  | _ -> error ~loc "expected a dimension name, integer, or arithmetic expression"
;;

let rec dimensions expr =
  match expr.pexp_desc with
  | Pexp_construct ({ txt = Lident "[]"; _ }, None) -> []
  | Pexp_construct
      ( { txt = Lident "::"; _ }
      , Some { pexp_desc = Pexp_tuple [ (None, head); (None, tail) ]; _ } ) ->
    dimension head :: dimensions tail
  | _ -> error ~loc:expr.pexp_loc "expected a list of dimensions"
;;

type tensor_shape =
  { prefix : string option
  ; suffix : dimension list
  }

let tensor_shape expr =
  match expr.pexp_desc with
  | Pexp_ident { txt = Lident prefix; _ } -> { prefix = Some prefix; suffix = [] }
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident "@"; _ }; _ }
      , [ (Nolabel, { pexp_desc = Pexp_ident { txt = Lident prefix; _ }; _ })
        ; (Nolabel, suffix)
        ] ) -> { prefix = Some prefix; suffix = dimensions suffix }
  | _ -> { prefix = None; suffix = dimensions expr }
;;

type requirement =
  { lhs : dimension
  ; relation : string
  ; rhs : dimension
  }

let rec requirements e =
  match e.pexp_desc with
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident "&&"; _ }; _ }
      , [ (Nolabel, l); (Nolabel, r) ] ) -> requirements l @ requirements r
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident op; _ }; _ }
      , [ (Nolabel, l); (Nolabel, r) ] ) ->
    let relation =
      match op with
      | "=" -> "Equal"
      | "<>" -> "Not_equal"
      | "<" -> "Less"
      | "<=" -> "Less_equal"
      | ">" -> "Greater"
      | ">=" -> "Greater_equal"
      | _ -> error ~loc:e.pexp_loc "unsupported dimension comparison %s" op
    in
    [ { lhs = dimension l; relation; rhs = dimension r } ]
  | _ -> error ~loc:e.pexp_loc "expected dimension comparisons joined by &&"
;;

type t =
  { loc : Location.t
  ; desc : desc
  }

and desc =
  | Tensor of tensor_shape option
  | Unit
  | Tree of Longident.t
  | Custom of expression
  | Option of t
  | Product of (string option * t) list

let rec parse ?field ty =
  let loc = ty.ptyp_loc in
  let dims =
    match Option.bind field (Attribute.get field_shape), Attribute.get shape ty with
    | Some _, Some _ -> error ~loc "duplicate shape"
    | Some e, _ | _, Some e -> Some e
    | _ -> None
  in
  let custom =
    match Option.bind field (Attribute.get field_override), Attribute.get override ty with
    | Some _, Some _ -> error ~loc "duplicate custom spec"
    | Some e, _ | _, Some e -> Some e
    | _ -> None
  in
  let desc =
    match custom, dims, ty.ptyp_desc with
    | Some _, Some _, _ -> error ~loc "a custom spec already defines its shape"
    | Some expr, None, _ -> Custom expr
    | ( None
      , dims
      , Ptyp_constr
          ( { txt =
                ( Ldot (Lident "Value", "t")
                | Ldot (Ldot (Lident ("Fox" | "Fox_core"), "Value"), "t") )
            ; _
            }
          , [] ) ) -> Tensor (Option.map tensor_shape dims)
    | None, Some _, _ -> error ~loc "[@shape] requires Value.t"
    | None, None, Ptyp_constr ({ txt = Lident "unit"; _ }, []) -> Unit
    | None, None, Ptyp_constr ({ txt = Ldot (m, "t"); _ }, []) ->
      Tree (Ldot (m, "fox_spec"))
    | None, None, Ptyp_constr ({ txt = Lident "t"; _ }, []) -> Tree (Lident "fox_spec")
    | None, None, Ptyp_tuple ts ->
      Product (List.map (fun (label, ty) -> label, parse ty) ts)
    | _ -> error ~loc "use Value.t, unit, Module.t, a tuple or [@fox.spec ...]"
  in
  { loc; desc }
;;

let rec runtime_dim ~loc statics = function
  | Const n -> [%expr Fox.Dim.Const [%e eint ~loc n]]
  | Var { txt; loc } ->
    if List.mem_assoc txt statics
    then [%expr Fox.Dim.Const [%e evar ~loc txt]]
    else [%expr Fox.Dim.Var [%e estring ~loc txt]]
  | Binary (ctor, a, b) ->
    pexp_construct
      ~loc
      (Located.mk ~loc (Longident.parse ("Fox.Dim." ^ ctor)))
      (Some (pexp_tuple ~loc (List.map (runtime_dim ~loc statics) [ a; b ])))
;;

(* Closed polymorphic variant types let ordinary .cmi matching compare the entire
   contract. No value, additional descriptor parameter or runtime check is needed. OCaml
   already checks argument labels and the underlying types. *)
let tag ~loc name args =
  let payload =
    match args with
    | [] -> []
    | _ -> [ ptyp_tuple ~loc args ]
  in
  ptyp_variant ~loc [ rtag ~loc (Located.mk ~loc name) (args = []) payload ] Closed None
;;

let declaration ~loc name manifest =
  type_declaration
    ~loc
    ~name:(Located.mk ~loc name)
    ~params:[]
    ~cstrs:[]
    ~kind:Ptype_abstract
    ~private_:Public
    ~manifest:(Some manifest)
;;

(* Names in a record schema can be referenced by another argument or a requirement. Only
   rename dimensions when the entire contract is local. *)
let rec has_external_dimensions { desc; _ } =
  match desc with
  | Tree _ | Custom _ -> true
  | Tensor _ | Unit -> false
  | Option t -> has_external_dimensions t
  | Product fields -> List.exists (fun (_, field) -> has_external_dimensions field) fields
;;

(* Custom dictionaries are ordinary expressions. Compare their spelling, with formatting
   removed, without evaluating user code in the PPX. *)
let custom_key expr =
  let key = Buffer.create 32 in
  Buffer.add_string key "Custom_";
  Pprintast.string_of_expression expr
  |> String.iter (function
    | ('a' .. 'z' | 'A' .. 'Z' | '0' .. '9') as c -> Buffer.add_char key c
    | c -> Printf.bprintf key "_%02x" (Char.code c));
  Buffer.contents key
;;

let encode ~loc ~bind statics =
  let variables = Hashtbl.create 8 in
  let prefixes = Hashtbl.create 4 in
  let register table kind name =
    if not (Hashtbl.mem table name)
    then Hashtbl.add table name (kind ^ string_of_int (Hashtbl.length table))
  in
  let rec bind_input { desc; _ } =
    match desc with
    | Tensor (Some { prefix; suffix }) ->
      Option.iter (register prefixes "P") prefix;
      List.iter
        (function
          | Var { txt; _ } ->
            if not (List.mem_assoc txt statics) then register variables "V" txt
          | Const _ | Binary _ -> ())
        suffix
    | Option t -> bind_input t
    | Product fields -> List.iter (fun (_, field) -> bind_input field) fields
    | Tensor None | Tree _ | Custom _ | Unit -> ()
  in
  List.iter bind_input bind;
  let rec dim = function
    | Const n -> tag ~loc ("D" ^ string_of_int n) []
    | Var { txt; loc } ->
      let key =
        match List.assoc_opt txt statics with
        | Some key -> key
        | None -> Option.value (Hashtbl.find_opt variables txt) ~default:("Dim_" ^ txt)
      in
      tag ~loc key []
    | Binary (op, a, b) -> tag ~loc op (List.map dim [ a; b ])
  in
  let rec spec { loc; desc } =
    match desc with
    | Tensor None -> tag ~loc "Unconstrained" []
    | Unit -> tag ~loc "Unit" []
    | Tensor (Some { prefix = None; suffix }) -> tag ~loc "Tensor" (List.map dim suffix)
    | Tensor (Some { prefix = Some prefix; suffix }) ->
      let key =
        Option.value (Hashtbl.find_opt prefixes prefix) ~default:("Prefix_" ^ prefix)
      in
      tag ~loc "Prefixed" (tag ~loc key [] :: List.map dim suffix)
    | Option t -> tag ~loc "Optional" [ spec t ]
    | Product fields -> tag ~loc "Tuple" (List.map (fun (_, field) -> spec field) fields)
    | Tree _ -> tag ~loc "Tree" []
    | Custom expr -> tag ~loc (custom_key expr) []
  in
  spec, dim
;;

type signature =
  { name : string
  ; statics : (string * string) list
  ; inputs : t list
  ; output : t
  ; requires : requirement list
  }

let function_declaration ~loc { name; statics; inputs; output; requires } =
  let keep_names = List.exists has_external_dimensions (output :: inputs) in
  let spec, dim = encode ~loc ~bind:(if keep_names then [] else inputs) statics in
  let inputs = tag ~loc "Inputs" (List.map spec inputs) in
  let output = tag ~loc "Output" [ spec output ] in
  let requires =
    tag
      ~loc
      "Requires"
      (List.map
         (fun { lhs; relation; rhs } -> tag ~loc relation (List.map dim [ lhs; rhs ]))
         requires)
  in
  declaration ~loc ("_fox_shape_" ^ name) (ptyp_tuple ~loc [ inputs; output; requires ])
;;

let record_declaration ~loc fields =
  let spec, _ = encode ~loc ~bind:[] [] in
  let fields = List.map (fun (_, field) -> spec field) fields in
  declaration ~loc "_fox_fields" (tag ~loc "Fields" fields)
;;
