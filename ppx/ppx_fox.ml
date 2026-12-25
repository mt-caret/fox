open Ppxlib
open Ast_builder.Default

let error ~loc fmt = Location.raise_errorf ~loc ("ppx_fox: " ^^ fmt)

let expression_attribute name context =
  Attribute.declare name context Ast_pattern.(single_expr_payload __) Fun.id
;;

let call = Attribute.declare "fox" Attribute.Context.expression Ast_pattern.(pstr nil) ()
let shape = expression_attribute "fox.shape" Attribute.Context.core_type
let field_shape = expression_attribute "fox.shape" Attribute.Context.label_declaration
let override = expression_attribute "fox.@spec" Attribute.Context.core_type
let field_override = expression_attribute "fox.@spec" Attribute.Context.label_declaration
let static = Attribute.declare_flag "fox.static" Attribute.Context.core_type
let requires = expression_attribute "fox.requires" Attribute.Context.value_binding
let function_requires = expression_attribute "fox.requires" Attribute.Context.expression

let function_name =
  Attribute.declare
    "fox.name"
    Attribute.Context.expression
    Ast_pattern.(single_expr_payload (estring __))
    Fun.id
;;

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

(* Packing and unpacking labelled tuples changes only the OCaml representation. The tree
   retains the same component order as an ordinary pair or triple. *)
let tuple_pat ~loc labels fields =
  match fields with
  | [ p ] -> p
  | _ ->
    Ppxlib_jane.Ast_builder.Default.ppat_tuple ~loc (List.combine labels fields) Closed
;;

let tuple_expr ~loc labels fields =
  match fields with
  | [ e ] -> e
  | _ -> Ppxlib_jane.Ast_builder.Default.pexp_tuple ~loc (List.combine labels fields)
;;

let product ~loc labels specs =
  let plain =
    match specs with
    | [ x ] -> x
    | [ x; y ] -> [%expr Fox.Spec.pair [%e x] [%e y]]
    | [ x; y; z ] -> [%expr Fox.Spec.triple [%e x] [%e y] [%e z]]
    | _ -> error ~loc "use one to three arguments, or group arguments in a record"
  in
  if List.length specs = 1 || List.for_all Option.is_none labels
  then plain
  else (
    let names = List.mapi (fun i _ -> "arg" ^ string_of_int i) specs in
    let pats = List.map (pvar ~loc) names
    and exprs = List.map (evar ~loc) names in
    [%expr
      Fox.Spec.map
        [%e plain]
        ~f:(fun [%p ppat_tuple ~loc pats] -> [%e tuple_expr ~loc labels exprs])
        ~f_inverse:(fun [%p tuple_pat ~loc labels pats] -> [%e pexp_tuple ~loc exprs])])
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
    let labels, specs =
      List.split
        (List.map
           (fun (label, ty) ->
             let field = spec statics ty in
             match label with
             | None -> label, field
             | Some name ->
               label, [%expr Fox.Spec.named [%e estring ~loc name] [%e field]])
           ts)
    in
    product ~loc labels specs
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

type argument =
  { label : string option
  ; name : string option
  ; pat : pattern
  ; ty : core_type
  }

let argument param =
  match param.pparam_desc with
  | Pparam_val (Optional _, _, _) ->
    error ~loc:param.pparam_loc "optional arguments are not supported"
  | Pparam_val
      (label, None, ({ ppat_desc = Ppat_constraint (inner, Some ty, []); _ } as pat)) ->
    let label =
      match label with
      | Labelled label -> Some label
      | _ -> None
    in
    let name =
      match label, inner.ppat_desc with
      | Some label, _ -> Some label
      | None, (Ppat_var name | Ppat_alias (_, name)) -> Some name.txt
      | None, _ -> None
    in
    { label; name; pat; ty }
  | _ ->
    error ~loc:param.pparam_loc "expected (pattern : type) or ~label:(pattern : type)"
;;

(* Static dimensions refer to the variables bound by the pattern, independently of the
   argument's label or the name used in diagnostics. *)
let static_names =
  object
    inherit [string list] Ast_traverse.fold as super
    method! attributes _ names = names

    method! pattern pat names =
      let names = super#pattern pat names in
      match pat.ppat_desc with
      | Ppat_var name | Ppat_alias (_, name) -> name.txt :: names
      | _ -> names
  end
;;

let arg_label = function
  | Some label -> Labelled label
  | None -> Nolabel
;;

let rec split_static = function
  | arg :: rest when Attribute.has_flag static arg.ty ->
    if Option.is_some (Attribute.get shape arg.ty)
       || Option.is_some (Attribute.get override arg.ty)
    then error ~loc:arg.ty.ptyp_loc "static arguments cannot have tensor specs";
    let fixed, dynamic = split_static rest in
    arg :: fixed, dynamic
  | dynamic ->
    List.iter
      (fun arg ->
        if Attribute.has_flag static arg.ty
        then error ~loc:arg.ty.ptyp_loc "static arguments must precede tensor arguments")
      dynamic;
    [], dynamic
;;

(* Let OCaml handle label resolution and partial application. Only a full application
   constructs the input tuple and enters the checked function. *)
let curry ~loc labels =
  let args = List.mapi (fun i label -> arg_label label, "arg" ^ string_of_int i) labels in
  let tuple = tuple_expr ~loc labels (List.map (fun (_, name) -> evar ~loc name) args) in
  let body =
    List.fold_right
      (fun (label, name) body -> pexp_fun ~loc label None (pvar ~loc name) body)
      args
      [%expr call [%e tuple]]
  in
  [%expr fun call -> [%e body]]
;;

let anonymous_name ~loc =
  let pos = loc.loc_start in
  Printf.sprintf "%s:%d:%d" pos.pos_fname pos.pos_lnum (pos.pos_cnum - pos.pos_bol + 1)
;;

let rec expand_function ~loc ~name ~requires expr =
  let params, result, body =
    match expr.pexp_desc with
    | Pexp_function
        ( params
        , { ret_type_constraint = Some (Pconstraint result); _ }
        , Pfunction_body body ) -> params, result, body
    | _ -> error ~loc "annotate the arguments and return type of the Fox function"
  in
  let fixed, dynamic = split_static (List.map argument params) in
  let statics =
    List.fold_left (fun acc arg -> static_names#pattern arg.pat acc) [] fixed
  in
  let labels = List.map (fun arg -> arg.label) dynamic in
  let input =
    product
      ~loc
      labels
      (List.mapi
         (fun i arg ->
           let loc = arg.ty.ptyp_loc in
           let name = Option.value arg.name ~default:("arg" ^ string_of_int (i + 1)) in
           [%expr Fox.Spec.named [%e estring ~loc name] [%e spec statics arg.ty]])
         dynamic)
  in
  let output = spec statics result in
  let requires =
    match requires with
    | None -> []
    | Some e -> requirements statics e
  in
  let pat = tuple_pat ~loc labels (List.map (fun arg -> arg.pat) dynamic) in
  let check = gen_symbol ~prefix:"_fox_check" () in
  let body, specs = expand_body ~statics ~check body in
  let fn =
    pexp_fun
      ~loc
      (Labelled "check_shape")
      None
      (pvar ~loc check)
      (pexp_fun ~loc Nolabel None pat (pexp_constraint ~loc body result))
  in
  let adapter = gen_symbol ~prefix:"curry" () in
  let calls = gen_symbol ~prefix:"calls" () in
  let create =
    [%expr
      let [%p pvar ~loc adapter] = [%e curry ~loc labels] in
      let [%p pvar ~loc calls] =
        { Fox.Fn.curry = [%e evar ~loc adapter]
        ; jvp = [%e evar ~loc adapter]
        ; vjp = [%e evar ~loc adapter]
        }
      in
      Fox.Fn.create_with_calls
        ~name:[%e estring ~loc name]
        ~requires:[%e elist ~loc requires]
        ~input:[%e input]
        ~output:[%e output]
        ~calls:[%e evar ~loc calls]
        ~grad:[%e evar ~loc calls]
        ~grad_and_value:[%e evar ~loc calls]
        [%e fn]]
  in
  let create =
    match specs with
    | [] -> create
    | _ -> pexp_let ~loc Nonrecursive specs create
  in
  List.fold_right
    (fun arg expr -> pexp_fun ~loc (arg_label arg.label) None arg.pat expr)
    fixed
    create

and expand_binding binding =
  let loc = binding.pvb_loc in
  let name =
    match binding.pvb_pat.ppat_desc with
    | Ppat_var name -> name.txt
    | _ -> error ~loc "expected a function name"
  in
  let binding, requires =
    match Attribute.consume requires binding with
    | None -> binding, None
    | Some (binding, e) -> binding, Some e
  in
  { binding with pvb_expr = expand_function ~loc ~name ~requires binding.pvb_expr }

and expand_local ~loc ~continuation expr =
  match expr.pexp_desc with
  | Pexp_let (Immutable, Nonrecursive, [ binding ], body) ->
    pexp_let ~loc Nonrecursive [ expand_binding binding ] (continuation body)
  | Pexp_function _ ->
    let name =
      match Attribute.get function_name expr with
      | Some name -> name
      | None -> anonymous_name ~loc
    in
    let requires = Attribute.get function_requires expr in
    expand_function ~loc ~name ~requires expr
  | _ -> error ~loc "expected let%%fox ... in ... or fun%%fox ..."

and expand_body ~statics ~check body =
  (* Build local specs next to the input and output specs so a local variable cannot
     shadow a static parameter used in a dimension expression. *)
  let specs = ref [] in
  let mapper =
    object (self)
      inherit Ast_traverse.map as super

      method! value_binding binding =
        let binding = super#value_binding binding in
        let pat, ty =
          match
            binding.pvb_constraint, binding.pvb_pat.ppat_desc, binding.pvb_expr.pexp_desc
          with
          | Some (Pvc_constraint { typ; _ }), _, _ -> binding.pvb_pat, Some typ
          | _, Ppat_constraint (pat, ty, _), _ -> pat, ty
          | _, _, Pexp_constraint (_, ty, _) -> binding.pvb_pat, ty
          | _ -> binding.pvb_pat, None
        in
        match ty with
        | Some ty when Option.is_some (Attribute.get shape ty) ->
          let loc = binding.pvb_loc in
          let name =
            match pat.ppat_desc with
            | Ppat_var name -> name.txt
            | Ppat_any -> "_"
            | _ -> error ~loc "expected a name for a tensor with [@shape]"
          in
          let id = gen_symbol ~prefix:"shape" () in
          let expr = [%expr Fox.Spec.named [%e estring ~loc name] [%e spec statics ty]] in
          specs := value_binding ~loc ~pat:(pvar ~loc id) ~expr :: !specs;
          let rhs =
            [%expr [%e evar ~loc check] [%e evar ~loc id] [%e binding.pvb_expr]]
          in
          { binding with pvb_expr = rhs }
        | _ -> binding

      method! expression expr =
        match expr.pexp_desc with
        | Pexp_extension ({ txt = "fox"; _ }, payload) ->
          (* A local function gets a fresh environment. Its continuation still belongs to
             the surrounding function. *)
          let loc = expr.pexp_loc in
          let inner =
            Ast_pattern.parse
              Ast_pattern.(single_expr_payload __)
              loc
              payload
              (expand_local ~loc ~continuation:self#expression)
          in
          { expr with pexp_desc = inner.pexp_desc }
        | _ -> super#expression expr

      method! structure_item item =
        match item.pstr_desc with
        | Pstr_extension (({ txt = "fox"; _ }, _), _) -> item
        | _ -> super#structure_item item
    end
  in
  let body = mapper#expression body in
  body, List.rev !specs
;;

(* The marker applies to the function expression itself, so aliases, qualified names and
   transformed functions need no special name resolution. *)
let calls =
  object
    inherit Ast_traverse.map as super

    method! expression expr =
      let expr = super#expression expr in
      match Attribute.consume call expr with
      | None -> expr
      | Some (fn, ()) ->
        let loc = expr.pexp_loc in
        [%expr Fox.Fn.curried [%e fn]]
  end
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
      Ast_pattern.(single_expr_payload __)
      (fun ~loc ~path:_ expr -> expand_local ~loc ~continuation:Fun.id expr)
  in
  Driver.register_transformation
    "ppx_fox"
    ~impl:calls#structure
    ~rules:Context_free.Rule.[ extension top_level; extension local ];
  Deriving.add
    "fox"
    ~str_type_decl:(Deriving.Generator.make_noarg derive)
    ~sig_type_decl:(Deriving.Generator.make_noarg derive_sig)
  |> Deriving.ignore
;;
