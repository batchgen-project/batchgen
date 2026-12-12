"""Worker control-plane state owners and engines.

Responsibility: Document how the worker package divides state and execution among subsystems.
Owns: None (stateless).
Depends on: No imports at package initialization.
Out of scope: Constructing engines or running the worker loop.

BatchGenWorker wires these modules and orchestrates the prefill and decode
loops. Each subsystem mutates the state it owns. Stateless engines receive
explicit inputs and collaborators and return decisions to the calling owner.
See MODULE.md for the owner and lifetime of each subsystem.
"""
