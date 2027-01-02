# Packaging openxla for OxCaml

**Use an opam pin for now.** The supported setup is Linux x86-64 with
[OxCaml 5.4.0+ox](building.md#ocaml-toolchain). The source package runs
`ppx_c_bindings` during installation. It needs the OxCaml repository and
the default opam repository. It works without a Fox-specific overlay.

## Try an installation

From an existing OxCaml switch, choose the same revision for the bindings
and the separately built [native adapter](building.md#native-build).
For example, run these commands from a checkout of that revision.

```sh
revision=$(git rev-parse HEAD)
opam pin add --no-action openxla.dev \
  "https://github.com/mt-caret/ocaml-openxla/archive/$revision.tar.gz"
opam install --with-test openxla
```

The [opam recipe](../openxla.opam.template) sets
`OPENXLA_BINDINGS_ONLY=1` for the package build. The installer needs
neither the OpenXLA submodule nor Bazel. The offline tests check shapes,
missing-backend errors and OxCaml's ownership rules. The test-only
`toplevel_expect_test` dependency runs the `.mlt` cases. The standard
[opam sandbox](https://opam.ocaml.org/doc/FAQ.html) can stay enabled.

To run computations, build the adapter from the same checkout and set
`OPENXLA_LIBRARY` to its absolute path. Normal `dune build`, `dune runtest`
and the CUDA profile still build and test the native implementation.

## Where to publish

- **OxCaml overlay.** The [OxCaml repository](https://github.com/oxcaml/opam-repository)
  distributes compiler releases, Jane Street previews and compatibility
  patches. For example, [the 5.4.0-ox9 update](https://github.com/oxcaml/opam-repository/pull/66)
  included the preview used here. This is where our
  [PPX](https://github.com/oxcaml/opam-repository/blob/b55228f98b66180813286ab3b6719436efb29529/packages/ppx_c_bindings/ppx_c_bindings.v0.18~preview.133.03%2B642/opam)
  comes from.
- **Default opam repository.** The [maintainers' guidance](https://github.com/oxcaml/opam-repository/issues/35)
  for third-party OxCaml packages is to depend on `"oxcaml"`.
  [The public entry](https://opam.ocaml.org/packages/oxcaml/) directs
  users to enable the overlay, which provides the working package.
  The [upstream change](https://github.com/ocaml/opam-repository/pull/29809)
  makes this compiler dependency expressible. It does not register
  overlay-only dependencies such as `ppx_c_bindings` in the public index.
- **Project overlay or pin.** A pin can use the source package directly.
  An overlay can supply versioned metadata and a checksummed URL for a
  group of consumers. [Fox](https://github.com/mt-caret/fox/pull/10)
  uses that approach to lock the bindings and runtime to the same commit.

## Next steps for a public release

1. Confirm with the opam-repository maintainers how they want the
   overlay-only PPX handled. Installing the current source package from
   the default index alone fails during dependency resolution.
2. If needed, use the [archive prototype](../tools/opam/package.py) to
   generate textual ML and C stubs in the locked OxCaml switch before
   publication. Run `opam exec -- python3 tools/opam/package.py 0.0.0~probe`.
   The result under `_build` has no install-time PPX dependency. Both this
   archive and the development package require OxCaml for modes, immutable
   arrays and allocation checks.
3. Tag the sources, publish a checksummed archive and document the
   matching adapter ABI. Test installation from the release URL on
   OxCaml 5.4.0+ox, followed by the CPU and optional CUDA tests and a Fox
   build. Submit the versioned package using the
   [opam-repository guidelines](https://github.com/ocaml/opam-repository/blob/master/CONTRIBUTING.md).
