(lang dune 3.20)

(name fox)

(generate_opam_files true)

(source
 (github mt-caret/fox))

(authors "mt-caret")

(maintainers "mt-caret")

(package
 (name fox)
 (synopsis "Autodiff and XLA JIT compilation for OCaml, inspired by JAX")
 (description
  "Fox is an OCaml library for automatic differentiation and just-in-time XLA compilation of tensor computations, inspired by JAX.")
 (depopts torch)
 (depends
  core
  core_unix
  base_quickcheck
  expect_test_helpers_core
  ppx_jane
  ppxlib
  ppxlib_jane
  ppx_typed_fields
  splittable_random
  openxla
  ox
  unboxed
  unboxed_indexing
  unique
  yojson
  (openxla_run :with-test)
  (torch :with-test)
  (toplevel_expect_test :with-test)
  (ocamlformat :with-dev-setup)
  (odoc
   (or :with-doc :with-dev-setup))
  (utop :with-dev-setup)))

(package
 (name fox_async)
 ; The workspace has no fox_async library until both Async dependencies are present.
 (allow_empty)
 (synopsis "Wait for and download Fox values from Async")
 (depends
  async
  core
  (fox (= :version))
  openxla_async
  ox
  ppx_jane))
