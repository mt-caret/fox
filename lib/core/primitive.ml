open! Core
module Id = Type_equal.Id

module type Static = sig
  type t [@@deriving compare, hash, sexp_of]
end

type 'p implementation =
  | Implements : 'backend Id.t * ('p -> 'backend) -> 'p implementation

module Implementations =
  Univ_map.Make1
    (Univ_map.Type_id_key)
    (struct
      type ('params, 'backend) t = 'params -> 'backend [@@deriving sexp_of]
    end)

type 'p declaration =
  { id : 'p Id.t
  ; compare : 'p -> 'p -> int
  ; fold : Hash.state -> 'p -> Hash.state
  ; cost : [ `Cheap | `Product | `Shared_product ]
  ; infer : 'p -> Shape.t iarray -> Shape.t Or_error.t
  ; implementations : 'p Implementations.t
  }

type t = T : 'p declaration * 'p -> t

let declare
  (type p)
  ?(cost = `Cheap)
  ~name
  (module P : Static with type t = p)
  ~infer
  implementations
  =
  let id = Id.create ~name P.sexp_of_t in
  let implementations =
    Iarray.fold
      implementations
      ~init:Implementations.empty
      ~f:(fun map (Implements (key, lower)) ->
        match Implementations.add map ~key ~data:lower with
        | `Ok map -> map
        | `Duplicate ->
          raise_s
            [%message
              "Duplicate primitive implementation"
                (name : string)
                ~backend:(Id.name key : string)])
  in
  { id; compare = P.compare; fold = P.hash_fold_t; cost; infer; implementations }
;;

let apply declaration static = T (declaration, static)

let matches (type p) (expected : p declaration) (T (actual, static)) : p option =
  match Id.same_witness expected.id actual.id with
  | None -> None
  | Some T -> Some static
;;

let name (T (op, _)) = Id.name op.id
let cost (T (op, _)) = op.cost
let sexp_of_t (T (op, x)) = Sexp.List [ Atom (Id.name op.id); Id.to_sexp op.id x ]

(* Hash only the generative identity and the options. The implementation closures are
   immutable properties of that identity and cannot be compared structurally. *)
let compare (T (a, x)) (T (b, y)) =
  match Id.same_witness a.id b.id with
  | Some T -> a.compare x y
  | None -> Id.Uid.compare (Id.uid a.id) (Id.uid b.id)
;;

let equal a b = compare a b = 0
let hash_fold_t state (T (op, x)) = op.fold (Id.hash_fold_t state op.id) x
let hash t = Hash.run hash_fold_t t

let infer (T (op, static) as primitive) operands =
  let%bind.Or_error output =
    op.infer static operands
    |> Or_error.tag_s ~tag:[%message "Invalid primitive operands" (primitive : t)]
  in
  if Iarray.exists output.dims ~f:(fun dim -> dim < 0)
  then
    Or_error.error_s
      [%message "Negative primitive dimension" (primitive : t) (output : Shape.t)]
  else Ok output
;;

let find (T (op, static)) ~backend =
  Option.map (Implementations.find op.implementations backend) ~f:(fun lower ->
    lower static)
;;

let find_exn primitive ~backend =
  match find primitive ~backend with
  | Some impl -> impl
  | None ->
    raise_s
      [%message
        "Missing primitive implementation"
          (primitive : t)
          ~backend:(Id.name backend : string)]
;;
