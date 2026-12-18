"""Mask settings shared by local inference, experiments and the TEE server."""


def beta_distribution(value):
    name = value.lower()
    if name in ("n", "normal"):
        return "normal"
    if name in ("u", "uniform"):
        return "uniform"
    raise ValueError("beta_dist must be N (normal) or U (uniform)")


def beta_injection_point(value):
    name = value.lower().replace("-", "_")
    if name in ("before", "before_layer0"):
        return "before_layer0"
    if name in ("after", "after_layer0"):
        return "after_layer0"
    raise ValueError("beta_injection must be before_layer0 or after_layer0")


def add_beta_arguments(parser):
    parser.add_argument("--beta-dist", "--beta_dist", type=beta_distribution,
                        choices=("normal", "uniform"), default="normal",
                        help="N/normal (default) or U/uniform")
    parser.add_argument("--beta-injection", "--beta_injection", type=beta_injection_point,
                        choices=("before_layer0", "after_layer0"), default="after_layer0",
                        help="Inject before or after (default) the trusted first block")
