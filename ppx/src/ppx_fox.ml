open Ppxlib
open Ast_builder.Default
open Contract

let call = Attribute.declare "fox" Attribute.Context.expression Ast_pattern.(pstr nil) ()

let static =
  Attribute.declare "fox.static" Attribute.Context.core_type Ast_pattern.__ Fun.id
;;

let embed = Attribute.declare_flag "@fox.embed" Attribute.Context.core_type
let parameter = Attribute.declare_flag "@fox.parameter" Attribute.Context.core_type

let consume_capture ty =
  let loc = ty.ptyp_loc in
  let capture ty policy =
    (match (parse ty).desc with
     | Tensor _ -> ()
     | _ -> error ~loc "a capture policy requires Value.t");
    Some (ty, fun x -> [%expr Fox_jit.Private.capture ~policy:[%e policy] [%e x]])
  in
  match Attribute.consume embed ty, Attribute.consume parameter ty with
  | None, None -> None
  | Some _, Some _ -> error ~loc "choose only one of [@fox.embed] and [@fox.parameter]"
  | Some (ty, ()), None -> capture ty [%expr `Embed]
  | None, Some (ty, ()) -> capture ty [%expr `Parameter]
;;

let reject_capture =
  object
    inherit Ast_traverse.iter as super

    method! core_type ty =
      if Attribute.has_flag embed ty || Attribute.has_flag parameter ty
      then
        error
          ~loc:ty.ptyp_loc
          "put a capture policy on a local binding or static parameter in let%%fox";
      super#core_type ty
  end
;;

let val_requires = expression_attribute "fox.requires" Attribute.Context.value_description
let requires = expression_attribute "fox.requires" Attribute.Context.value_binding
let function_requires = expression_attribute "fox.requires" Attribute.Context.expression

let function_name =
  Attribute.declare
    "fox.name"
    Attribute.Context.expression
    Ast_pattern.(single_expr_payload (estring __))
    Fun.id
;;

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

(* The tree for (a, b, c, d) is (a, (b, (c, d))). Use the same nesting for the specs and
   both conversions, keeping labels on the public flat tuple. *)
let product ~loc labels specs =
  let rec nest pair = function
    | [] -> error ~loc "expected a nonempty product"
    | [ x ] -> x
    | x :: xs -> pair x (nest pair xs)
  in
  let nested = nest (fun x y -> [%expr Fox.Spec.pair [%e x] [%e y]]) specs in
  match labels with
  | [ _ ] | [ None; None ] -> nested
  | _ ->
    let names = List.mapi (fun i _ -> "arg" ^ string_of_int i) specs in
    let pats = List.map (pvar ~loc) names
    and exprs = List.map (evar ~loc) names in
    let nested_pat = nest (fun x y -> ppat_tuple ~loc [ x; y ]) pats in
    let nested_expr = nest (fun x y -> pexp_tuple ~loc [ x; y ]) exprs in
    [%expr
      Fox.Spec.map
        [%e nested]
        ~f:(fun [%p nested_pat] -> [%e tuple_expr ~loc labels exprs])
        ~f_inverse:(fun [%p tuple_pat ~loc labels pats] -> [%e nested_expr])]
;;

let rec spec statics { loc; desc } =
  match desc with
  | Tensor None -> [%expr Fox.Spec.value]
  | Tensor (Some { prefix; suffix }) ->
    let dims = elist ~loc (List.map (runtime_dim ~loc statics) suffix) in
    (match prefix with
     | None -> [%expr Fox.Spec.tensor [%e dims]]
     | Some name -> [%expr Fox.Spec.tensor ~prefix:[%e estring ~loc name] [%e dims]])
  | Tree path -> pexp_ident ~loc (Located.mk ~loc path)
  | Custom expr -> expr
  | Option t -> [%expr Fox.Spec.option [%e spec statics t]]
  | Product ts ->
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
;;

type argument =
  { label : arg_label
  ; default : expression option
  ; name : string option
  ; pat : pattern
  ; ty : core_type
  }

let tuple_label = function
  | Labelled l | Optional l -> Some l
  | Nolabel -> None
;;

(* Rebind static captures when the checked body runs, before dynamic patterns can shadow
   them. Constructing the descriptor must not register a capture. *)
let capture_static arg (args, body) =
  match consume_capture arg.ty with
  | None -> arg :: args, body
  | Some (ty, capture) ->
    let loc = arg.ty.ptyp_loc in
    (match arg.pat.ppat_desc with
     | Ppat_constraint (({ ppat_desc = Ppat_var id; _ } as inner), _, modes) ->
       let pat = { arg.pat with ppat_desc = Ppat_constraint (inner, Some ty, modes) } in
       ( { arg with pat; ty } :: args
       , [%expr
           let [%p pvar ~loc id.txt] = [%e capture (evar ~loc id.txt)] in
           [%e body]] )
     | _ -> error ~loc "a static capture requires a named parameter")
;;

(* In an implementation [?x] binds an option, while an interface [?x:t] names its payload.
   Keep the original pattern for unpacking the checked argument. *)
let optional_payload ty =
  match ty.ptyp_desc with
  | Ptyp_constr ({ txt = Lident "option" | Ldot (Lident "Option", "t"); _ }, [ payload ])
    ->
    if Option.is_some (Attribute.get shape ty)
       || Option.is_some (Attribute.get override ty)
    then error ~loc:ty.ptyp_loc "put the tensor spec on the value inside the option";
    payload
  | _ -> error ~loc:ty.ptyp_loc "annotate an optional tensor argument with an option type"
;;

let argument param =
  match param.pparam_desc with
  | Pparam_val
      (label, default, ({ ppat_desc = Ppat_constraint (inner, Some ty, []); _ } as pat))
    ->
    let ty =
      let static = Attribute.get static ty in
      if Option.is_none static then reject_capture#core_type ty;
      match static, label, default with
      | Some (PStr []), _, _ -> ty
      | Some _, _, _ ->
        error ~loc:ty.ptyp_loc "name static arguments in the parameter pattern"
      | None, Optional _, Some _ ->
        error ~loc:ty.ptyp_loc "only [@static] arguments can have default values"
      | None, Optional _, None -> optional_payload ty
      | None, _, _ -> ty
    in
    let name =
      match tuple_label label, inner.ppat_desc with
      | Some label, _ -> Some label
      | None, (Ppat_var name | Ppat_alias (_, name)) -> Some name.txt
      | None, _ -> None
    in
    { label; default; name; pat; ty }
  | _ ->
    error ~loc:param.pparam_loc "expected (pattern : type) or ~label:(pattern : type)"
;;

(* A static axis names a position in an argument, even when the interface and the
   implementation bind different variables or ignore some fields. *)
let rec static_bindings path pat =
  let component i pat = static_bindings (path ^ "_" ^ string_of_int i) pat in
  let field key pat =
    static_bindings (Printf.sprintf "%s_F%d_%s" path (String.length key) key) pat
  in
  match pat.ppat_desc with
  | Ppat_var id -> [ id.txt, path ]
  | Ppat_alias (p, id) -> (id.txt, path) :: static_bindings path p
  | Ppat_constraint (p, _, _)
  | Ppat_open (_, p)
  | Ppat_lazy p
  | Ppat_construct (_, Some (_, p))
  | Ppat_variant (_, Some p)
  | Ppat_or (p, _) -> static_bindings path p
  | Ppat_tuple (ps, _) | Ppat_unboxed_tuple (ps, _) ->
    List.mapi
      (fun i (label, p) ->
        match label with
        | None -> component i p
        | Some key -> field key p)
      ps
    |> List.concat
  | Ppat_record (fields, _) | Ppat_record_unboxed_product (fields, _) ->
    List.concat_map (fun (id, p) -> field (Longident.name id.txt) p) fields
  | Ppat_array (_, ps) -> List.concat (List.mapi component ps)
  | _ -> []
;;

let rec split_static = function
  | arg :: rest when Option.is_some (Attribute.get static arg.ty) ->
    if Option.is_some (Attribute.get shape arg.ty)
       || Option.is_some (Attribute.get override arg.ty)
    then error ~loc:arg.ty.ptyp_loc "static arguments cannot have tensor specs";
    let fixed, dynamic = split_static rest in
    arg :: fixed, dynamic
  | dynamic ->
    List.iter
      (fun arg ->
        if Option.is_some (Attribute.get static arg.ty)
        then error ~loc:arg.ty.ptyp_loc "static arguments must precede tensor arguments")
      dynamic;
    [], dynamic
;;

(* Let OCaml handle label resolution and partial application. Only a full application
   constructs the input tuple and enters the checked function. *)
let curry ~loc dynamic =
  let args = List.mapi (fun i arg -> arg.label, "arg" ^ string_of_int i) dynamic in
  let labels = List.map (fun (label, _) -> tuple_label label) args in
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

let contract ~loc ~name ~requires args result =
  let fixed, dynamic = split_static args in
  if dynamic = [] then error ~loc "expected at least one dynamic argument";
  reject_capture#core_type result;
  let statics =
    List.mapi (fun i arg -> static_bindings ("S" ^ string_of_int i) arg.pat) fixed
    |> List.rev
    |> List.concat
  in
  let inputs =
    List.map
      (fun arg ->
        let t = parse arg.ty in
        match arg.label with
        | Optional _ -> { t with desc = Option t }
        | Labelled _ | Nolabel -> t)
      dynamic
  in
  let output = parse result in
  let requires =
    match requires with
    | None -> []
    | Some e -> requirements e
  in
  fixed, dynamic, { name; statics; inputs; output; requires }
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
  let fixed, dynamic, signature =
    contract ~loc ~name ~requires (List.map argument params) result
  in
  let statics = signature.statics in
  let labels = List.map (fun arg -> tuple_label arg.label) dynamic in
  let input =
    product
      ~loc
      labels
      (List.mapi
         (fun i (arg, input) ->
           let loc = arg.ty.ptyp_loc in
           let name = Option.value arg.name ~default:("arg" ^ string_of_int (i + 1)) in
           [%expr Fox.Spec.named [%e estring ~loc name] [%e spec statics input]])
         (List.combine dynamic signature.inputs))
  in
  let output = spec statics signature.output in
  let requires =
    List.map
      (fun (l, r) -> pexp_tuple ~loc (List.map (runtime_dim ~loc statics) [ l; r ]))
      signature.requires
  in
  let pat = tuple_pat ~loc labels (List.map (fun arg -> arg.pat) dynamic) in
  let check = gen_symbol ~prefix:"_fox_check" () in
  let body, specs = expand_body ~statics ~check body in
  let fixed, body =
    let body = pexp_fun ~loc Nolabel None pat (pexp_constraint ~loc body result) in
    List.fold_right capture_static fixed ([], body)
  in
  let fn = pexp_fun ~loc (Labelled "check_shape") None (pvar ~loc check) body in
  let adapter = gen_symbol ~prefix:"curry" () in
  let calls = gen_symbol ~prefix:"calls" () in
  let create =
    [%expr
      let [%p pvar ~loc adapter] = [%e curry ~loc dynamic] in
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
  ( List.fold_right
      (fun arg expr -> pexp_fun ~loc arg.label arg.default arg.pat expr)
      fixed
      create
  , signature )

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
  let expr, signature = expand_function ~loc ~name ~requires binding.pvb_expr in
  { binding with pvb_expr = expr }, signature

and expand_local ~loc ~continuation expr =
  match expr.pexp_desc with
  | Pexp_let (Immutable, Nonrecursive, [ binding ], body) ->
    pexp_let ~loc Nonrecursive [ fst (expand_binding binding) ] (continuation body)
  | Pexp_function _ ->
    let name =
      match Attribute.get function_name expr with
      | Some name -> name
      | None -> anonymous_name ~loc
    in
    let requires = Attribute.get function_requires expr in
    fst (expand_function ~loc ~name ~requires expr)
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
        let annotated pat ty ~replace =
          let binding =
            match Option.bind ty consume_capture with
            | None -> binding
            | Some (ty, capture) ->
              let binding = replace ty in
              { binding with pvb_expr = capture binding.pvb_expr }
          in
          pat, ty, binding
        in
        let pat, ty, binding =
          match
            binding.pvb_constraint, binding.pvb_pat.ppat_desc, binding.pvb_expr.pexp_desc
          with
          | Some (Pvc_constraint c), _, _ ->
            annotated binding.pvb_pat (Some c.typ) ~replace:(fun typ ->
              { binding with pvb_constraint = Some (Pvc_constraint { c with typ }) })
          | _, Ppat_constraint (pat, ty, modes), _ ->
            annotated pat ty ~replace:(fun ty ->
              let ppat_desc = Ppat_constraint (pat, Some ty, modes) in
              { binding with pvb_pat = { binding.pvb_pat with ppat_desc } })
          | _, _, Pexp_constraint (expr, ty, modes) ->
            annotated binding.pvb_pat ty ~replace:(fun ty ->
              let pexp_desc = Pexp_constraint (expr, Some ty, modes) in
              { binding with pvb_expr = { binding.pvb_expr with pexp_desc } })
          | _ -> binding.pvb_pat, None, binding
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
          let expr =
            [%expr Fox.Spec.named [%e estring ~loc name] [%e spec statics (parse ty)]]
          in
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
      ] ) -> List.map (fun field -> field, parse ~field field.pld_type) fields
  | _ -> error ~loc "[@@deriving fox] expects a single record type t"
;;

let derive ~loc ~path:_ decl =
  let fields = fields ~loc decl in
  let specs =
    List.map
      (fun (field, schema) ->
        let loc = field.pld_loc in
        let name = field.pld_name.txt in
        let key = estring ~loc name in
        let label = Located.lident ~loc name in
        let spec_name = "spec_" ^ name in
        let rhs = spec [] schema in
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
  pstr_type ~loc Recursive [ record_declaration ~loc fields ]
  :: [%str
       let fox_spec : t Fox.Spec.t = [%e pexp_let ~loc Nonrecursive bindings expr]
       let tree_of_t x = Fox.Spec.tree_of_t fox_spec x
       let t_of_tree tree = Fox.Spec.t_of_tree fox_spec tree]
;;

let derive_sig ~loc ~path:_ decl =
  let contract =
    match decl with
    | ( _
      , [ { ptype_name = { txt = "t"; _ }
          ; ptype_kind = Ptype_abstract
          ; ptype_manifest = None
          ; ptype_params = []
          ; _
          }
        ] ) -> []
    | _ -> [ psig_type ~loc Recursive [ record_declaration ~loc (fields ~loc decl) ] ]
  in
  contract
  @ [%sig:
      val fox_spec : t Fox.Spec.t

      include Fox_core.Treeable.S with type t := t]
      .psg_items
;;

(* Construct the signature using only types. In particular, a value of an abstract type
   need not expose its dictionary to clients of the function. *)
let signature_arg label ty =
  reject_capture#core_type ty;
  let loc = ty.ptyp_loc in
  let name = tuple_label label in
  let pat =
    match Attribute.get static ty with
    | None -> ppat_any ~loc
    | Some (PStr []) ->
      (match name with
       | None -> ppat_any ~loc
       | Some l -> pvar ~loc l)
    | Some
        (PStr
          [ { pstr_desc =
                Pstr_eval ({ pexp_desc = Pexp_ident { txt = Lident x; _ }; _ }, [])
            ; _
            }
          ]) -> pvar ~loc x
    | Some (PPat (p, None)) -> p
    | Some _ -> error ~loc "expected [@static], [@static name] or [@static? pattern]"
  in
  { label; default = None; name; pat; ty }
;;

let rec signature_args ty =
  match ty.ptyp_desc with
  | Ptyp_arrow (label, arg, result, [], []) ->
    let args, result = signature_args result in
    (* In [t -> Value.t [@shape ...]] the parser puts the attribute on the arrow, whereas
       parentheses put it directly on the result. *)
    let attrs = ty.ptyp_attributes @ result.ptyp_attributes in
    signature_arg label arg :: args, { result with ptyp_attributes = attrs }
  | Ptyp_arrow _ -> error ~loc:ty.ptyp_loc "modes on Fox arguments are not supported"
  | _ -> [], ty
;;

(* Do not repeat the contract attributes in each generated AD type. *)
let erase_contract =
  object
    inherit Ast_traverse.map as super

    method! core_type ty =
      let ty =
        Attribute.remove_seen
          Attribute.Context.core_type
          [ T shape; T override; T static ]
          ty
      in
      super#core_type ty
  end
;;

let descriptor_type ~loc fixed dynamic output =
  let erase arg = { arg with ty = erase_contract#core_type arg.ty } in
  let fixed = List.map erase fixed in
  let dynamic = List.map erase dynamic in
  let output = erase_contract#core_type output in
  let arrows args result =
    List.fold_right (fun arg t -> ptyp_arrow ~loc arg.label arg.ty t) args result
  in
  let packed_type arg =
    match arg.label with
    | Optional _ -> [%type: [%t arg.ty] option]
    | Labelled _ | Nolabel -> arg.ty
  in
  let input =
    match dynamic with
    | [ arg ] -> packed_type arg
    | args ->
      Ppxlib_jane.Ast_builder.Default.ptyp_tuple
        ~loc
        (List.map (fun a -> tuple_label a.label, packed_type a) args)
  in
  let calls result =
    let call = arrows dynamic result in
    let jvp = arrows dynamic [%type: tangents:[%t input] -> [%t result] * [%t result]] in
    let vjp =
      arrows dynamic [%type: cotangents:[%t result] -> [%t result] * [%t input]]
    in
    [%type: ([%t input], [%t result], [%t call], [%t jvp], [%t vjp]) Fox.Fn.calls]
  in
  let both = [%type: Fox_core.Value.t * [%t input]] in
  arrows
    fixed
    [%type:
      ( [%t input] -> [%t output]
        , [%t calls output]
        , [%t calls input]
        , [%t calls both] )
        Fox.Fn.descriptor]
;;

let expand_signature ~loc value =
  let value, requires =
    match Attribute.consume val_requires value with
    | None -> value, None
    | Some (value, e) -> value, Some e
  in
  let args, result = signature_args value.pval_type in
  let fixed, dynamic, signature =
    contract ~loc ~name:value.pval_name.txt ~requires args result
  in
  let ty = descriptor_type ~loc fixed dynamic result in
  [ psig_type ~loc Recursive [ function_declaration ~loc signature ]
  ; psig_value ~loc { value with pval_type = ty }
  ]
;;

let () =
  let top_level =
    Extension.declare_inline
      "fox"
      Extension.Context.structure_item
      Ast_pattern.(pstr (pstr_value nonrecursive (__ ^:: nil) ^:: nil))
      (fun ~loc ~path:_ binding ->
        let binding, signature = expand_binding binding in
        [ pstr_type ~loc Recursive [ function_declaration ~loc signature ]
        ; pstr_value ~loc Nonrecursive [ binding ]
        ])
  in
  let signature =
    Extension.declare_inline
      "fox"
      Extension.Context.signature_item
      Ast_pattern.(psig (signature (psig_value __ ^:: nil)))
      (fun ~loc ~path:_ value -> expand_signature ~loc value)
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
    (* Supported sites consume the policy on the exact type they rewrote. Never discard an
       annotation left elsewhere in a pattern or expression. *)
    ~impl:(fun items ->
      reject_capture#structure items;
      calls#structure items)
    ~intf:(fun items ->
      reject_capture#signature items;
      items)
    ~rules:Context_free.Rule.[ extension top_level; extension signature; extension local ];
  Deriving.add
    "fox"
    ~str_type_decl:(Deriving.Generator.make_noarg derive)
    ~sig_type_decl:(Deriving.Generator.make_noarg derive_sig)
  |> Deriving.ignore
;;
