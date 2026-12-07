"""Worker control-plane state owners and engines.

BatchGenWorker wires these modules and orchestrates the prefill and decode
loops. Each subsystem mutates the state it owns. Stateless engines receive
explicit inputs and collaborators and return decisions to the calling owner.
See MODULE.md for the owner and lifetime of each subsystem.
"""
