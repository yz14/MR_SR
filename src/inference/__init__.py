"""Optional volume-level inference. Disabled policies keep the original predictor."""


def build_policy(options, device):
    if options is None or not options.enabled:
        return None
    from .ip001 import IP001Policy

    return IP001Policy(options, device)


def restore_policy(details: dict, device):
    if "inference" not in details:
        return None
    from .options import Inference

    return build_policy(Inference.model_validate(details["inference"]), device)
