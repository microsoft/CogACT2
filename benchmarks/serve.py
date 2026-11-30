"""Start the inference server with a benchmark's validated model settings."""
import importlib
from pathlib import Path
import sys

if not __package__:  # run.sh also works from outside the source checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogact.inference import serve as inference


def main(argv=None):
    parser = inference.server_parser(__doc__)
    parser.add_argument("--protocol", required=True, help="Benchmark protocol module")
    args = parser.parse_args(argv)
    protocol = importlib.import_module(args.protocol)
    settings = getattr(protocol, "model_settings", protocol)
    options, batching = inference.serving_options(args, protocol.MODEL_OPTIONS,
                                                 getattr(protocol, "SERVER_OPTIONS", None))
    checkpoint = inference.verify_checkpoint(args.checkpoint, use_ema=protocol.EXPECTED_MODEL_CONFIG["ema"])
    settings.validate_checkpoint(checkpoint)
    inference.serve(
        checkpoint, settings.BACKBONE_PIN, options, image_types=settings.IMAGE_TYPES, host=args.host, port=args.port,
        metadata={**batching, "history_offset": settings.HISTORY_OFFSET,
                  "history_state": protocol.EXPECTED_MODEL_CONFIG["history_state"]},
        source_dir=Path(protocol.__file__).resolve().parent,
    )


if __name__ == "__main__":
    main()
