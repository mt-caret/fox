(** A two-layer Kipf–Welling graph convolutional network for node classification. Inputs
    are a float feature matrix of shape [N × F] and an [Int64] edge list of shape [2 × E].
    List each undirected edge once, without self-loops. *)

open! Core
open! Fox_core

val example : (Value.t * Value.t) Model.t

(** Classify nodes using a signal from a marked node in their component. Validation uses a
    separate graph with different connectivity. *)
val training : (Value.t * Value.t) Training.t

(** Predict paper topics on the Cora citation graph. All nodes participate in message
    passing. Twenty labels per topic are used for training and the rest for validation. *)
val dataset : unit -> (Value.t * Value.t) Training.t
