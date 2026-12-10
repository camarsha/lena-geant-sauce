import argparse
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
import sys

import awkward as ak
import numpy as np
import polars as pl
import uproot


MAIN_COLUMNS = frozenset({"module", "channel", "adc", "tdc", "angle", "evt_ts"})
SUM_FREE_COLUMNS = MAIN_COLUMNS | {"transition_energy", "transition_idx"}

HPGE_MODULE = 225
NAI_MODULE = 112
NAI_SEGMENTS = 16


@dataclass(frozen=True)
class FieldSpec:
    source: str
    dest: str


def parse_field_specs(parser, values, option):
    specs = []
    for value in values:
        source, separator, dest = value.partition("=")
        source = source.strip()
        dest = dest.strip() if separator else source
        if not source or not dest:
            parser.error(
                f"{option} expects SOURCE or SOURCE=DEST, got {value!r}"
            )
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


def read_branch(tree, source):
    return tree[source].array()


def first_value(array):
    if isinstance(array, ak.Array):
        if array.ndim > 1:
            array = ak.firsts(array)
        try:
            array = ak.fill_none(array, 0.0)
        except (TypeError, ValueError):
            # Non-numeric branches keep nulls rather than being filled with 0.0.
            pass

    return ak.to_numpy(array)


def read_scaled_branch(tree, source, scale):
    return (ak.to_numpy(read_branch(tree, source)) * scale).astype(np.float64)


def extract_field_array(tree, spec):
    return first_value(read_branch(tree, spec.source))


def load_event_branches(tree):
    return {
        "hpge": read_scaled_branch(tree, "fEnergyGe", scale=1000.0),
        "hpge_time": first_value(read_branch(tree, "fGeTime")),
        "hpge_angle": first_value(read_branch(tree, "fGeCreationDirectionz")),
        "nai_segs": [
            read_scaled_branch(tree, f"fEnergyNaI_seg{i:02}", scale=1000.0)
            for i in range(NAI_SEGMENTS)
        ],
        "nai_time": first_value(read_branch(tree, "fNaITime")),
    }


def load_sum_free_branches(tree):
    try:
        transitions = read_branch(tree, "fPrimaryGammaE")
        hpge_sums = read_branch(tree, "fPrimaryGammaEdepGe")
    except uproot.KeyInFileError:
        print("No sum data found.")
        return None

    transition_energies = np.unique(ak.to_numpy(ak.flatten(transitions)))
    return {
        "transitions": transitions,
        "hpge_sums": hpge_sums,
        "transition_energies": transition_energies,
    }


def build_main_table(
    event_branches, hpge_channel, zero_include, main_field_arrays
):
    print("Loading ROOT branches.")
    hpge = event_branches["hpge"]
    hpge_time = event_branches["hpge_time"]
    hpge_angle = event_branches["hpge_angle"]
    nai_segs = event_branches["nai_segs"]
    nai_time = event_branches["nai_time"]

    print("Converting HPGe")
    hpge_mask = np.ones(len(hpge), dtype=bool) if zero_include else hpge > 0.0
    main_field_series = {
        dest: pl.Series(dest, values)
        for dest, values in main_field_arrays.items()
    }

    hpge_idx = np.flatnonzero(hpge_mask)
    hpge_data = {
        "module": np.full(len(hpge_idx), HPGE_MODULE, dtype=np.int64),
        "channel": np.full(len(hpge_idx), hpge_channel, dtype=np.int64),
        "adc": hpge[hpge_idx],
        "tdc": hpge_time[hpge_idx],
        "angle": hpge_angle[hpge_idx],
        "evt_ts": hpge_idx,
    }
    for dest, series in main_field_series.items():
        hpge_data[dest] = series.gather(hpge_idx)

    nai_evt_indices = []
    nai_channels = []
    nai_adc = []
    nai_tdc = []
    print("Converting NaI Segments")
    for seg_id, seg in enumerate(nai_segs):
        idx = np.flatnonzero((seg > 0.0) & hpge_mask)
        nai_evt_indices.append(idx)
        nai_channels.append(np.full(len(idx), seg_id, dtype=np.int64))
        nai_adc.append(seg[idx])
        nai_tdc.append(nai_time[idx])

    nai_idx = np.concatenate(nai_evt_indices)
    nai_data = {
        "module": np.full(len(nai_idx), NAI_MODULE, dtype=np.int64),
        "channel": np.concatenate(nai_channels),
        "adc": np.concatenate(nai_adc),
        "tdc": np.concatenate(nai_tdc),
        "angle": pl.Series(
            "angle",
            np.full(len(nai_idx), None, dtype=object),
            dtype=pl.Float64,
        ),
        "evt_ts": nai_idx,
    }
    for dest, series in main_field_series.items():
        nai_data[dest] = series.gather(nai_idx)

    df = pl.concat(
        [pl.DataFrame(hpge_data), pl.DataFrame(nai_data)],
        how="vertical_relaxed",
    )

    # Recover the original per-event ordering: HPGe row first, then NaI
    # segments in increasing channel order.
    return (
        df.with_columns(
            pl.when(pl.col("module") == HPGE_MODULE)
            .then(0)
            .otherwise(1)
            .alias("__row_type")
        )
        .sort(["evt_ts", "__row_type", "channel"])
        .drop("__row_type")
    )


def build_sum_free_table(
    event_branches,
    sum_free_branches,
    hpge_channel,
    zero_include,
    sum_free_field_arrays,
):
    if sum_free_branches is None:
        return pl.DataFrame()
    print("Starting Sum-Free Conversion")
    hpge = event_branches["hpge"]
    hpge_time = event_branches["hpge_time"]
    hpge_angle = event_branches["hpge_angle"]
    hpge_mask = np.ones(len(hpge), dtype=bool) if zero_include else hpge > 0.0
    selected_events = np.flatnonzero(hpge_mask)

    transitions = sum_free_branches["transitions"][hpge_mask]
    hpge_sums = sum_free_branches["hpge_sums"][hpge_mask]
    transition_energies = sum_free_branches["transition_energies"]

    counts = ak.to_numpy(ak.num(transitions, axis=1))
    event_idx = np.repeat(selected_events, counts)
    flat_t = ak.to_numpy(ak.flatten(transitions, axis=1)).astype(np.float64)
    flat_e = ak.to_numpy(ak.flatten(hpge_sums, axis=1)).astype(np.float64)
    transition_idx = np.searchsorted(transition_energies, flat_t)
    print("Converting HPGe sum-free")
    data = {
        "module": np.full(len(event_idx), HPGE_MODULE, dtype=np.int64),
        "channel": np.full(len(event_idx), hpge_channel, dtype=np.int64),
        "adc": flat_e,
        "tdc": hpge_time[event_idx],
        "transition_energy": flat_t,
        "transition_idx": transition_idx,
        "angle": hpge_angle[event_idx],
        "evt_ts": event_idx,
    }
    for dest, values in sum_free_field_arrays.items():
        data[dest] = pl.Series(dest, values).gather(event_idx)

    return pl.DataFrame(data)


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
        validate_field_specs(main_field_specs, r, MAIN_COLUMNS, "--field")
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

    event_branches = load_event_branches(r)
    sum_free_branches = load_sum_free_branches(r)

    df = build_main_table(
        event_branches,
        args.hpge_channel,
        args.zero_include,
        main_field_arrays,
    )
    df.write_parquet(outfile)

    df_sum_free = build_sum_free_table(
        event_branches,
        sum_free_branches,
        args.hpge_channel,
        args.zero_include,
        sum_free_field_arrays,
    )
    df_sum_free.write_parquet(outfile_sum)


if __name__ == "__main__":
    main()
