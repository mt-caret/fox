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
let static = Attribute.declare_flag "fox.static" Attribute.Context.core_type
let requires = expression_attribute "fox.requires" Attribute.Context.value_binding

let rec dimension statics expr =
  let loc = expr.pexp_loc in
  match expr.pexp_desc with
  | Pexp_constant (Pconst_integer (_, None)) -> [%expr Fox.Dim.Const [%e expr]]
  | Pexp_ident { txt = Lident name; _ } ->
    if List.mem name statics
    then [%expr Fox.Dim.Const [%e expr]]
    else [%expr Fox.Dim.Var [%e estring ~loc name]]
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
    pexp_construct
      ~loc
      (Located.mk ~loc (Longident.parse ("Fox.Dim." ^ ctor)))
      (Some (pexp_tuple ~loc (List.map (dimension statics) [ l; r ])))
  | _ -> error ~loc "expected a dimension name, integer, or arithmetic expression"
;;

let rec dimensions statics expr =
  match expr.pexp_desc with
  | Pexp_construct ({ txt = Lident "[]"; _ }, None) -> []
  | Pexp_construct
      ( { txt = Lident "::"; _ }
      , Some { pexp_desc = Pexp_tuple [ (None, head); (None, tail) ]; _ } ) ->
    dimension statics head :: dimensions statics tail
  | _ -> error ~loc:expr.pexp_loc "expected a list of dimensions"
;;

let product ~loc = function
  | [ x ] -> x
  | [ x; y ] -> [%expr Fox.Spec.pair [%e x] [%e y]]
  | [ x; y; z ] -> [%expr Fox.Spec.triple [%e x] [%e y] [%e z]]
  | _ -> error ~loc "use one to three arguments, or group arguments in a record"
;;

(* [get] matches the user's pattern. [set] matches its complement to retain the other
   arguments, then rebuilds the input with the selected values. Project the corresponding
   specs in the same traversal. *)
type projection =
  { retained : pattern
  ; rebuild : expression
  ; selected : (pattern * expression * expression) option
  }

let rec project pat input =
  let loc = pat.ppat_loc in
  match pat.ppat_desc with
  | Ppat_var { txt; _ } ->
    let x = evar ~loc txt in
    { retained = ppat_any ~loc; rebuild = x; selected = Some (pat, x, input) }
  | Ppat_any ->
    let name = gen_symbol ~prefix:"held" () in
    { retained = pvar ~loc name; rebuild = evar ~loc name; selected = None }
  | Ppat_tuple (fields, Closed) ->
    let split =
      match fields with
      | [ _; _ ] -> [%expr Fox.Spec.unpair [%e input]]
      | [ _; _; _ ] -> [%expr Fox.Spec.untriple [%e input]]
      | _ -> error ~loc "%%wrt supports pairs and triples"
    in
    let bindings, parts =
      List.split
        (List.map
           (function
             | None, p ->
               let name = gen_symbol ~prefix:"spec" () in
               let part = project p (evar ~loc name) in
               let binding =
                 if Option.is_some part.selected then pvar ~loc name else ppat_any ~loc
               in
               binding, part
             | Some _, p -> error ~loc:p.ppat_loc "%%wrt expects unlabelled tuples")
           fields)
    in
    let selected =
      match List.filter_map (fun part -> part.selected) parts with
      | [] -> None
      | kept ->
        let pat = ppat_tuple ~loc (List.map (fun (p, _, _) -> p) kept) in
        let value = pexp_tuple ~loc (List.map (fun (_, v, _) -> v) kept) in
        let spec = product ~loc (List.map (fun (_, _, s) -> s) kept) in
        let spec =
          [%expr
            let [%p ppat_tuple ~loc bindings] = [%e split] in
            [%e spec]]
        in
        Some (pat, value, spec)
    in
    { retained = ppat_tuple ~loc (List.map (fun p -> p.retained) parts)
    ; rebuild = pexp_tuple ~loc (List.map (fun p -> p.rebuild) parts)
    ; selected
    }
  | _ -> error ~loc "%%wrt expects variables, _, pairs or triples"
;;

let expand_wrt ~loc ~path:_ pat =
  match project pat [%expr input] with
  | { selected = None; _ } -> error ~loc "%%wrt must select at least one argument"
  | { retained; rebuild; selected = Some (selected, value, spec) } ->
    [%expr
      { Fox.Wrt.get = (fun [%p pat] -> [%e value])
      ; set = (fun [%p retained] [%p selected] -> [%e rebuild])
      ; spec = (fun input -> [%e spec])
      }]
;;

let rec spec ?field statics ty =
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
  match custom, dims, ty.ptyp_desc with
  | Some _, Some _, _ -> error ~loc "a custom spec already defines its shape"
  | Some expr, None, _ -> expr
  | ( None
    , dims
    , Ptyp_constr
        ( { txt =
              Ldot (Lident "Value", "t") | Ldot (Ldot (Lident "Fox_core", "Value"), "t")
          ; _
          }
        , [] ) ) ->
    (match dims with
     | None -> [%expr Fox.Spec.value]
     | Some e -> [%expr Fox.Spec.tensor [%e elist ~loc (dimensions statics e)]])
  | None, Some _, _ -> error ~loc "[@shape] requires Value.t"
  | None, None, Ptyp_constr ({ txt = Ldot (m, "t"); _ }, []) ->
    pexp_ident ~loc (Located.mk ~loc (Ldot (m, "fox_spec")))
  | None, None, Ptyp_constr ({ txt = Lident "t"; _ }, []) -> [%expr fox_spec]
  | None, None, Ptyp_tuple ts ->
    product
      ~loc
      (List.map
         (function
           | None, t -> spec statics t
           | _ -> error ~loc "labelled tuples require [@fox.spec ...]")
         ts)
  | _ -> error ~loc "use Value.t, Module.t, a pair, a triple or [@fox.spec ...]"
;;

let rec requirements statics e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident "="; _ }; _ }
      , [ (Nolabel, l); (Nolabel, r) ] ) ->
    [ pexp_tuple ~loc (List.map (dimension statics) [ l; r ]) ]
  | Pexp_apply
      ( { pexp_desc = Pexp_ident { txt = Lident "&&"; _ }; _ }
      , [ (Nolabel, l); (Nolabel, r) ] ) ->
    requirements statics l @ requirements statics r
  | _ -> error ~loc "expected dimension equalities joined by &&"
;;

let expand_binding binding =
  let loc = binding.pvb_loc in
  let name =
    match binding.pvb_pat.ppat_desc with
    | Ppat_var name -> name.txt
    | _ -> error ~loc "expected a function name"
  in
  let params, result, body =
    match binding.pvb_expr.pexp_desc with
    | Pexp_function
        ( params
        , { ret_type_constraint = Some (Pconstraint result); _ }
        , Pfunction_body body ) -> params, result, body
    | _ -> error ~loc "annotate the arguments and return type of let%%fox"
  in
  let args =
    List.map
      (fun param ->
        match param.pparam_desc with
        | Pparam_val
            ( Nolabel
            , None
            , ({ ppat_desc =
                   Ppat_constraint ({ ppat_desc = Ppat_var name; _ }, Some ty, [])
               ; _
               } as pat) ) -> name.txt, pat, ty
        | _ -> error ~loc:param.pparam_loc "expected (name : type)")
      params
  in
  let rec split_static = function
    | (name, pat, ty) :: rest when Attribute.has_flag static ty ->
      if Option.is_some (Attribute.get shape ty)
         || Option.is_some (Attribute.get override ty)
      then error ~loc:ty.ptyp_loc "static arguments cannot have tensor specs";
      let fixed, dynamic = split_static rest in
      (name, pat, ty) :: fixed, dynamic
    | dynamic ->
      List.iter
        (fun (_, _, ty) ->
          if Attribute.has_flag static ty
          then error ~loc:ty.ptyp_loc "static arguments must precede tensor arguments")
        dynamic;
      [], dynamic
  in
  let fixed, dynamic = split_static args in
  let statics = List.map (fun (name, _, _) -> name) fixed in
  let input =
    product
      ~loc
      (List.map
         (fun (name, _, ty) ->
           let loc = ty.ptyp_loc in
           [%expr Fox.Spec.named [%e estring ~loc name] [%e spec statics ty]])
         dynamic)
  in
  let output = spec statics result in
  let binding, requires =
    match Attribute.consume requires binding with
    | None -> binding, []
    | Some (binding, e) -> binding, requirements statics e
  in
  let pat = ppat_tuple ~loc (List.map (fun (_, pat, _) -> pat) dynamic) in
  let fn = pexp_fun ~loc Nolabel None pat (pexp_constraint ~loc body result) in
  let create =
    [%expr
      Fox.Fn.create
        ~name:[%e estring ~loc name]
        ~requires:[%e elist ~loc requires]
        ~input:[%e input]
        ~output:[%e output]
        [%e fn]]
  in
  let expr =
    List.fold_right
      (fun (_, pat, _) expr -> pexp_fun ~loc Nolabel None pat expr)
      fixed
      create
  in
  { binding with pvb_expr = expr }
;;

let fields ~loc = function
  | ( _
    , [ { ptype_kind = Ptype_record fields
        ; ptype_name = { txt = "t"; _ }
        ; ptype_params = []
        ; _
        }
      ] ) -> fields
  | _ -> error ~loc "[@@deriving fox] expects a single record type t"
;;

let derive ~loc ~path:_ decl =
  let fields = fields ~loc decl in
  let specs =
    List.map
      (fun field ->
        let loc = field.pld_loc in
        let name = field.pld_name.txt in
        let key = estring ~loc name in
        let label = Located.lident ~loc name in
        let spec_name = "spec_" ^ name in
        let rhs = spec ~field [] field.pld_type in
        let binding = value_binding ~loc ~pat:(pvar ~loc spec_name) ~expr:rhs in
        let s = evar ~loc spec_name in
        let schema = [%expr [%e key], Fox.Spec.schema [%e s]] in
        let write =
          [%expr [%e key], Fox.Spec.tree_of_t [%e s] [%e pexp_field ~loc [%expr x] label]]
        in
        let read = label, [%expr Fox.Spec.field [%e s] tree [%e key]] in
        binding, schema, write, read)
      fields
  in
  let bindings = List.map (fun (b, _, _, _) -> b) specs in
  let schemas = elist ~loc (List.map (fun (_, s, _, _) -> s) specs) in
  let write = elist ~loc (List.map (fun (_, _, w, _) -> w) specs) in
  let read = pexp_record ~loc (List.map (fun (_, _, _, r) -> r) specs) None in
  let expr =
    [%expr
      let module T = struct
        type nonrec t = t

        let tree_of_t (x : t) = Fox.Spec.node [%e write]
        let t_of_tree tree : t = [%e read]
      end
      in
      Fox.Spec.tree ~schema:(Fox.Spec.Schema.Node [%e schemas]) (module T)]
  in
  [%str
    let fox_spec : t Fox.Spec.t = [%e pexp_let ~loc Nonrecursive bindings expr]
    let tree_of_t x = Fox.Spec.tree_of_t fox_spec x
    let t_of_tree tree = Fox.Spec.t_of_tree fox_spec tree]
;;

let derive_sig ~loc ~path:_ decl =
  let _ = fields ~loc decl in
  [%sig:
    val fox_spec : t Fox.Spec.t

    include Fox_core.Treeable.S with type t := t]
    .psg_items
;;

let () =
  let top_level =
    Extension.declare
      "fox"
      Extension.Context.structure_item
      Ast_pattern.(pstr (pstr_value nonrecursive (__ ^:: nil) ^:: nil))
      (fun ~loc ~path:_ binding ->
        pstr_value ~loc Nonrecursive [ expand_binding binding ])
  in
  let local =
    Extension.declare
      "fox"
      Extension.Context.expression
      Ast_pattern.(single_expr_payload (pexp_let nonrecursive (__ ^:: nil) __))
      (fun ~loc ~path:_ binding body ->
        pexp_let ~loc Nonrecursive [ expand_binding binding ] body)
  in
  let wrt =
    Extension.declare
      "wrt"
      Extension.Context.expression
      Ast_pattern.(ppat __ none)
      expand_wrt
  in
  Driver.register_transformation
    "ppx_fox"
    ~rules:Context_free.Rule.[ extension top_level; extension local; extension wrt ];
  Deriving.add
    "fox"
    ~str_type_decl:(Deriving.Generator.make_noarg derive)
    ~sig_type_decl:(Deriving.Generator.make_noarg derive_sig)
  |> Deriving.ignore
;;
