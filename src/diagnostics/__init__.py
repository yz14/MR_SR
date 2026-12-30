"""Opt-in training diagnostics. No model-specific layers or training state live here."""


def training_observers(output, model, debug, spec, train, op, config):
    """Shared by normal training and the train-only overfit experiment."""
    modules = conflicts = None
    if debug.activations.enabled or debug.module_updates.enabled:
        from .modules import ModuleDiagnostics

        modules = ModuleDiagnostics(output, model, debug)
    if debug.gradient_conflict.enabled:
        from .conflict import GradientConflicts

        conflicts = GradientConflicts(output, debug.gradient_conflict, spec, train, op, config)
    return modules, conflicts
