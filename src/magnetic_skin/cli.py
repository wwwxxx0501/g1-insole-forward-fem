import argparse
import json

from .contact import FlatPunchIndentation, SphereIndentation
from .pipeline import MagneticSkinSimulator
from .validation import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnetic tactile-skin simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("simulate", help="run one spherical indentation")
    sim.add_argument("--x", type=float, default=0.0)
    sim.add_argument("--y", type=float, default=0.0)
    sim.add_argument("--depth", type=float, default=0.0007)
    sim.add_argument("--radius", type=float, default=0.004)
    sim.add_argument("--indenter", choices=("sphere", "flat"), default="sphere")
    val = sub.add_parser("validate", help="run synthetic verification suite")
    val.add_argument("--quick", action="store_true")
    val.add_argument("--output", default="validation_report.json")
    args = parser.parse_args()
    if args.command == "simulate":
        contact_type = SphereIndentation if args.indenter == "sphere" else FlatPunchIndentation
        result = MagneticSkinSimulator().simulate(contact_type(args.x, args.y, args.depth, args.radius))
        payload = {"converged": result.deformation.converged,
                   "reaction_force_n": result.deformation.reaction_force_n,
                   "min_jacobian": result.deformation.min_jacobian,
                   "hall_output_t": result.hall_output_t.tolist()}
    else:
        payload = run_all(args.output, args.quick)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
