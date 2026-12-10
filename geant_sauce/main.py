import argparse
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
import sys

import awkward as ak
import numpy as np
import polars as pl
from tqdm import tqdm
import uproot


MAIN_COLUMNS = frozenset({"module", "channel", "adc", "tdc", "angle", "evt_ts"})
SUM_FREE_COLUMNS = MAIN_COLUMNS | {"transition_energy", "transition_idx"}


@dataclass(frozen=True)
class FieldSpec:
    source: str
    dest: str


def add_event(event_list, **kwargs):
    event_list.append(kwargs)


def parse_field_specs(parser, values, option):
    specs = []
    for value in values:
        source, separator, dest = value.partition("=")
        source = source.strip()
        dest = dest.strip() if separator else source
        if not source or not dest:
            parser.error(f"{option} expects SOURCE or SOURCE=DEST, got {value!r}")
        specs.append(FieldSpec(source=source, dest=dest))
    return specs


def validate_field_specs(specs, tree, reserved, option):
    available = set(tree.keys())
    destinations = set()

    for spec in specs:
        if spec.source not in available:
            matches = get_close_matches(spec.source, available, n=1)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ValueError(
                f"{option}: ROOT branch {spec.source!r} was not found.{hint}"
            )
        if spec.dest in reserved:
            raise ValueError(
                f"{option}: destination {spec.dest!r} collides with an existing "
                "output column."
            )
        if spec.dest in destinations:
            raise ValueError(
                f"{option}: destination {spec.dest!r} was requested more than once."
            )
        destinations.add(spec.dest)


def extract_field_array(tree, spec):
    array = tree[spec.source].array()

    if isinstance(array, ak.Array):
        if array.ndim > 1:
            array = ak.firsts(array)
        try:
            array = ak.fill_none(array, 0.0)
        except (TypeError, ValueError):
            # Non-numeric branches keep nulls rather than being filled with 0.0.
            pass

    return ak.to_numpy(array)


def main():
    parser = argparse.ArgumentParser(
        prog="geant-sauce",
        description="Convert a LENAGe simulation to sauce compatible parquet file.",
        epilog="Author: Caleb Marshall 2025",
    )

    parser.add_argument(
        "root_file", help="ROOT file that has the geant simulation data."
    )
    parser.add_argument(
        "parquet_file",
        help="Name of the output Parquet file. Default will be constructed from ROOT file name.",
        nargs="?",
        default=None,
    )

    parser.add_argument(
        "-c",
        "--hpge_channel",
        help="Channel of the hpge detector.",
        type=int,
        default=0,
    )

    parser.add_argument(
        "-z",
        "--zero_include",
        help="Include zero-energy hits in the data frames.",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--field",
        action="append",
        default=[],
        metavar="SOURCE[=DEST]",
        help="Add a ROOT branch to the main event table, optionally renaming it.",
    )

    parser.add_argument(
        "--sum-free-field",
        action="append",
        default=[],
        metavar="SOURCE[=DEST]",
        help="Add a ROOT branch to the _sum_free table, optionally renaming it.",
    )

    # print help if not enough arguments
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    filename = args.root_file
    if args.parquet_file is None:
        outfile = Path(filename).with_suffix(".parquet")
    else:
        outfile = Path(args.parquet_file)
    outfile_sum = outfile.with_name(outfile.stem + "_sum_free" + outfile.suffix)

    main_field_specs = parse_field_specs(parser, args.field, "--field")
    sum_free_field_specs = parse_field_specs(
        parser, args.sum_free_field, "--sum-free-field"
    )

    r = uproot.open(filename)["fTree;1/RawMC"]

    try:
        validate_field_specs(
            main_field_specs, r, MAIN_COLUMNS, "--field"
        )
        validate_field_specs(
            sum_free_field_specs, r, SUM_FREE_COLUMNS, "--sum-free-field"
        )
    except ValueError as error:
        parser.error(str(error))

    main_field_arrays = {
        spec.dest: extract_field_array(r, spec) for spec in main_field_specs
    }
    sum_free_field_arrays = {
        spec.dest: extract_field_array(r, spec) for spec in sum_free_field_specs
    }

    n_events = r.num_entries
    hpge = r["fEnergyGe"].array().to_numpy() * 1000.0
    hpge_time = ak.fill_none(ak.firsts(r["fGeTime"].array()), 0.0).to_numpy()
    hpge_angle = ak.fill_none(
        ak.firsts(r["fGeCreationDirectionz"].array()), 0.0
    ).to_numpy()
    nai_segs = [
        r[f"fEnergyNaI_seg{i:02}"].array().to_numpy() * 1000.0
        for i in range(16)
    ]
    nai_time = ak.fill_none(ak.firsts(r["fNaITime"].array()), 0.0).to_numpy()

    # this handles the per transition energy deposition.
    # first create a map of the transitions that are present
    sum_data = True
    try:
        transitions = r["fPrimaryGammaE"].array()
        transitions_unique = np.unique(ak.flatten(transitions))
        transition_map = {float(k): v for v, k in enumerate(transitions_unique)}
        hpge_sums = r["fPrimaryGammaEdepGe"].array()
    except uproot.KeyInFileError:
        print("No sum data found.")
        sum_data = False

    events = []
    sum_events = []
    for i in tqdm(range(n_events)):
        if hpge[i] > 0.0 or args.zero_include:
            add_event(
                events,
                module=225,
                channel=args.hpge_channel,
                adc=hpge[i],
                tdc=hpge_time[i],
                angle=hpge_angle[i],
                evt_ts=i,
                **{dest: values[i] for dest, values in main_field_arrays.items()},
            )
            # handle individual transitions.
            if sum_data:
                for t, e in zip(transitions[i], hpge_sums[i]):
                    # we are mapping these to different modules
                    idx = transition_map[float(t)]
                    # this is also a hack for now where the tdc is the transition energy
                    add_event(
                        sum_events,
                        module=225,
                        channel=args.hpge_channel,
                        adc=e,
                        tdc=hpge_time[i],
                        transition_energy=t,
                        transition_idx=idx,
                        angle=hpge_angle[
                            i
                        ],  # needs to be updated at some point.
                        evt_ts=i,
                        **{
                            dest: values[i]
                            for dest, values in sum_free_field_arrays.items()
                        },
                    )

            for seg_id, seg in enumerate(nai_segs):
                if seg[i] > 0.0:
                    add_event(
                        events,
                        module=112,
                        channel=seg_id,
                        adc=seg[i],
                        tdc=nai_time[i],
                        evt_ts=i,
                        **{
                            dest: values[i]
                            for dest, values in main_field_arrays.items()
                        },
                    )
    df = pl.DataFrame(events)
    df.write_parquet(outfile)

    df_sum = pl.DataFrame(sum_events)
    df_sum.write_parquet(outfile_sum)


if __name__ == "__main__":
    main()
