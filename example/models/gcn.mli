(** A two-layer Kipf–Welling graph convolutional network for node classification. Inputs
    are a float feature matrix of shape [N × 3] and an [Int64] edge list of shape [2 × E].
    List each undirected edge once, without self-loops. Each row of the output contains
    two logits for the corresponding node. *)

open! Core
open! Fox_core

val example : (Value.t * Value.t) Model.t
