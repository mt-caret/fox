(lang dune 3.17)

(name openxla)

(subst disabled)

(generate_opam_files true)

(source
 (github mt-caret/ocaml-openxla))

(authors "Masayuki Takeda")

(maintainers "Masayuki Takeda")

(license MIT)

(package
 (name openxla)
 (synopsis "OCaml bindings to OpenXLA for CPU and CUDA")
 (depends
  (ocaml
   (>= 5.4))
  oxcaml
  base
  dune
  ox
  ppx_c_bindings
  ppx_jane
  ppxlib
  (ocamlformat :with-dev-setup)
  (core :with-test)
  (expect_test_helpers_core :with-test)
  (toplevel_expect_test :with-test)))

(package
 (name openxla_run)
 (synopsis "Launch local OpenXLA workers on disjoint sets of GPUs")
 (depends
  (ocaml (>= 5.4))
  oxcaml
  core
  core_unix
  dune
  ppx_jane))

(package
 (name openxla_async)
 (synopsis "Wait for OpenXLA buffers, copy results and compile from Async")
 (depends
  (ocaml (>= 5.4))
  oxcaml
  async
  core
  dune
  (openxla (= :version))
  ox
  ppx_jane
  unique))
