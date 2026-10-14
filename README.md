Graph-conditioned reinforcement learning relies on a structural embedding of
the state-transition graph to generalize across topologically similar states.
The Graph-XCS architecture uses the smallest non-trivial eigenvectors of the
normalized graph Laplacian as this embedding, computing it once and holding it
fixed throughout training. While principled and deterministic, the spectral
embedding commits to a geometry before any reward signal has been observed,
and it is graph-specific, offering no path to inductive transfer across
topologies. This work replaces the spectral embedding with a trainable Graph
Neural Network (GNN) encoder based on GraphSAGE, GIN, and GCN message passing.
The encoder consumes raw node features---position coordinates, role flags, and
wall bits---together with the graph edge index, and produces $k$-dimensional
L2-normalized node embeddings. It is trained end-to-end with a linear
per-action Q-head via a temporal-difference objective, so gradients from the
reward signal flow directly into the structural representation. The
classifier-matching contract of the downstream Graph-XCS pipeline is preserved
exactly. Experiments on a synthetic $10 \times 10$ maze with $71$ navigable
states demonstrate that the encoder forward pass produces unit-norm rows to
machine precision, that the TD loss produces non-zero gradients on every
parameter group, and that after training adjacent node pairs occupy
substantially closer positions in embedding space than random pairs, with
principal components correlating with BFS distance-to-goal. The results
establish that the deterministic spectral prior can be substituted with a
learned alternative without breaking the classifier contract.
