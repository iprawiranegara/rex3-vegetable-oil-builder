# Production configuration

The existing `build` command described here uses proportional allocation.
For the separate refining scenario, use `build-revised` and the
[revised reproduction instructions](revised-reproduction.md). Its inputs and
receipts differ from this production contract.

This page describes the runtime configuration for the published 2022 REX3
build. It does not include source downloads, local locations, source hashes,
or generated outputs. Obtain the inputs described in
[`ATTRIBUTION.md`](../release/ATTRIBUTION.md), review their current terms, and
record the hash of each selected file before running a command.

## Base-build inputs

The base-build configuration declares three primary REX3 matrices, three base
axes, and the climate-change extension.

| Public matrix | Publisher variable | Stored shape | Output shape | Declared orientation |
| --- | --- | ---: | ---: | --- |
| `Z` | `T_REX3` | 30,807 × 30,807 | 30,807 × 30,807 | `as_is` |
| `Y` | `Y_REX3` | 189 × 30,807 | 30,807 × 189 | `transpose` |
| `Q` | `Q_REX3` | 30,807 × 18 | 18 × 30,807 | `transpose` |

The sector-country axis has 30,807 ordered two-field labels. The final-demand
axis has 189 ordered country labels, and the base impact axis has 18 labels.
The separate climate-change source is declared as the 6 × 30,807 × 28
`d_CC_REX3_timeline` variable, with axis order
`stressor_sector_year`, ordered year labels through 2022, and an `absolute`
value kind. Its six labels form the additional impact rows.

Every item in `sources` needs a portable `source_id`, its user-selected
runtime location, SHA-256 hash, public role, and public identity. Include the
matrix files, the climate-change source, and every label file. The resulting
base receipt records file basenames and hashes, never the runtime locations.

Use the following disk-backed settings in the base-build configuration:

```json
{
  "profile": "production",
  "backend": "hdf5-schur-cupy",
  "year": 2022,
  "tolerance": 1e-7,
  "staged_hdf5": {
    "scratch_directory": "SCRATCH_DIRECTORY",
    "rows_per_block": 256,
    "tile_dimension": 256,
    "leaf_dimension": 1024,
    "inverse_residual_sample_count": 16
  }
}
```

`scratch_directory` must already exist. For `build-base`, the capacity check
includes the inverse work and short-lived row-friendly copies of the three
primary matrices. The command removes those copies when it ends. It stops
before creating output if the required space or a CUDA device is unavailable.

## Unsplit parent accounts for buyer-side development

The `parent_baseline.load_parent_baseline()` Python helper reads the base HDF5
and its matching `build-base` receipt. It checks the receipt and source axes,
then reads the two oil-parent sales rows, processing purchases by buyer
country, total output, and the labelled value-added row. It also reports the
column gap (`x` minus intermediate purchases minus value added) without
forcing it to zero. It reads `Z` in row blocks and writes no files.

Use the same sector order in every country and one final-demand column per
country in that country order. Oil-child shares and accounts are not present
in the unsplit source. This helper does not infer them. The current `build`
command still uses the proportional allocation workflow below.

## Final-build inputs

The final-build configuration names the validated base HDF5, the allocation
bundle produced by `import-allocation` and `prepare-weights`, a user-selected
output directory, the 189-country expansion layout, the 189 final-demand
country indices, and the same `staged_hdf5` settings.

It also declares `source_identities`. There must be one identity for every
source fingerprint in the base HDF5, including label inputs. Each identity
contains exactly `source_id`, `publisher`, `acquisition_url`,
`expected_format`, `attribution`, `reuse_condition`, `version`,
`retrieved_at`, and `sha256`. The source IDs and hashes must match the base
HDF5 exactly. The builder rejects an omitted, additional, or mismatched entry.

For a production run, the packaged country concordance, item map, and
vegetable-oil scope map are loaded automatically. The base-country order must
match the country concordance before allocation or inverse calculations begin.

## Independent validation

Run `validate` after `build` as a separate command. For a disk-backed output,
it repeats the receipt binding, HDF5 checksum and schema checks, block-wise
`x`, `A`, `B`, and `S` identities, and deterministic inverse-residual samples.
The build-time validation report also records sampled parent-total conservation
against the selected base HDF5.
