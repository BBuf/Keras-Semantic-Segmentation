"""Parse training options without importing the historical Keras stack."""

import argparse


def parse_bool(value):
    normalized = value.lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def positive_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("gpu_count must be at least one")
    return count


def add_device_options(parser):
    parser.add_argument("--multi_gpus", type=parse_bool, default=True,
                        help="Allow replication when gpu_count is greater than one")
    parser.add_argument("--gpu_count", type=positive_count, default=1,
                        help="Number of devices requested for replication")


def training_model(model, args):
    """Keep the original model unless replication is explicitly requested."""
    if not args.multi_gpus or args.gpu_count == 1:
        return model
    from keras.utils import multi_gpu_model
    return multi_gpu_model(model, gpus=args.gpu_count)
