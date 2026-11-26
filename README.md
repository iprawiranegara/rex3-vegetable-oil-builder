# rex3-vegetable-oil-builder

`rex3-vegetable-oil-builder` is **Vegetable oil disaggregation builder for REX3 database**.
Its Python package is `rex3_vegetable_oil_builder` and its public command is
`rex3-vegetable-oil`.

The builder turns user-acquired REX3 and allocation inputs into a local
vegetable-oil-disaggregated REX3 database. Source downloads and generated
scientific output are not bundled. No raw data, HDF5/database files, tensors,
inverse matrices, caches, credentials, or local paths are package files.

## Revised refining scenario

`build-revised` implements crude reassignment, refining value bridges,
purchase-based processing-child sizing with an export floor, extraction-based
fallback corrections and source-parent direct-account proxies. It requires
an unsplit REX3 account and explicitly supplied retained allocation/trade
inputs. UN Comtrade is a calculation input for this route. The older `build`
command below remains the proportional allocation method; its FAOSTAT importer
does not prepare all inputs required by the revised route.

```text
rex3-vegetable-oil build-revised --config REVISED_CONFIG.json --stage build
rex3-vegetable-oil build-revised --config REVISED_CONFIG.json --stage inverses
rex3-vegetable-oil build-revised --config REVISED_CONFIG.json --stage validate
```

Read [the revised methodology](docs/revised-methodology.md) and
[reproduction instructions](docs/revised-reproduction.md) before running it.
Retained-input reproduction does not establish fresh-download equality for
every upstream vintage. The revised output has a separate scenario receipt;
it is not automatically an accepted input to the older `oil-split-spa`
receipt contract.

## Builder-first workflow

1. Obtain the declared REX3 2022 matrices, labels, and needed extension input
   from the publisher. Obtain the needed 2022 FAOSTAT trade and
   crop-production inputs from FAOSTAT.
2. Run `build-base` to create an undisintegrated base HDF5 and its separate
   base-build receipt.
3. Run `import-allocation` to convert official FAOSTAT bulk CSV sources to
   normalized allocation rows, then run `prepare-weights` to create the
   allocation weights.
4. Run `build`. `build-base`, `build`, and `validate` use the three canonical
   release maps packaged with the installed builder.
5. Run `validate` as a separate check of the resulting HDF5 and
   vegetable-oil rebuild receipt.
6. Pass the accepted database and matching receipt to `oil-split-spa`.

## Commands

```text
rex3-vegetable-oil build-base --config RAW_INPUT_CONFIG.json --output BASE.h5 --receipt BASE_RECEIPT.json
rex3-vegetable-oil import-allocation --trade-source TRADE_SOURCE.csv --production-source PRODUCTION_SOURCE.csv --output-dir ALLOCATION_DIR
rex3-vegetable-oil prepare-weights --trade ALLOCATION_DIR/trade-allocation.csv --production ALLOCATION_DIR/production-allocation.csv --countries COUNTRY_1,COUNTRY_2 --output WEIGHTS.json
rex3-vegetable-oil build --config BUILD_CONFIG.json
rex3-vegetable-oil validate --database vegetable-oil.h5 --receipt vegetable-oil-rebuild-receipt.json
```

`build-base` writes the undisintegrated base HDF5 and a receipt with the
separate `rex3-base-build-receipt-1` schema. This base-build receipt is not the
final vegetable-oil rebuild receipt.

`import-allocation` reads 2022 FAOSTAT CSV sources and writes
`trade-allocation.csv`, `production-allocation.csv`, and an
`allocation-import-receipt.json` in the chosen local output directory.
`prepare-weights` reads the two normalized CSV files. The resulting allocation
bundle is an input to `build`.

## Allocation-input preparation

`import-allocation` is the supported raw-source boundary. It accepts the
normalized CSV members of the official FAOSTAT crop-production and
detailed-trade bulk downloads. It streams the files and selects 2022 rows with
the required element, unit `t`, a mapped country code, and an included item
code. It uses the packaged country concordance and item map by default, so the
source files do not need pre-filtering. Rows outside that declared selection
are ignored. An unknown header, malformed selected value, duplicate selected
observation, or zero-total country or bilateral pair stops the command.

Missing selected items within an observed country or bilateral pair become
explicit zero values. No uniform or implicit fallback share is used. The
command does not borrow a share or substitute another source. Crop-production
shares are written for both target parent sectors for domestic allocation.
Trade shares are written for both target parent sectors for bilateral
allocation. See
`docs/allocation-input-preparation.md` for the input columns and coverage
rules.

Omit `--countries` to import the full published country order. Supply it only
for a reviewed subset, in that order.

Production `build` requires a JSON configuration with the declared profile,
base HDF5, allocation bundle, output directory, numerical backend and
tolerances, year, release version, layout, final-demand country indices, and
source identities. Production uses year 2022 and the 189-country,
163-parent-sector, 171-expanded-sector layout. The `test-fixture` profile is
for synthetic tests.

## Production disk-backed build

The published production profile uses `hdf5-schur-cupy`. It first writes a
short-lived, row-friendly scratch copy of each primary matrix, then reads and
writes matrix tiles on disk. CuPy is used only for the leaf inversions. This
avoids loading the full 32,319 by 32,319 matrices into memory. The primary
declared REX3 matrices must be available as sliceable HDF5 datasets; a source
that cannot be read that way stops before a public output is created.

Both the base-build configuration and the final-build configuration need a
`staged_hdf5` object. Its `scratch_directory` names an existing user-selected
directory. The remaining settings are optional bounded-work settings:

```json
{
  "backend": "hdf5-schur-cupy",
  "staged_hdf5": {
    "scratch_directory": "SCRATCH_DIRECTORY",
    "rows_per_block": 256,
    "tile_dimension": 256,
    "leaf_dimension": 1024,
    "inverse_residual_sample_count": 16
  }
}
```

Before either production output is created, the builder checks that the
scratch directory exists, estimates the required capacity, and confirms that
CuPy can access a CUDA device. For `build-base`, the estimate includes the
short-lived primary-matrix copies. The command removes those copies when it
ends. It stops if any preflight check fails; it does not switch to NumPy or
reduce the calculation silently. During `build`, the builder writes the ten
public HDF5 groups in blocks, samples inverse residuals, and checks sampled
parent-total conservation against the base database.
See [the production configuration reference](docs/production-configuration.md)
for the declared source variables, axes, and required configuration fields.

The final vegetable-oil rebuild receipt retains exactly these eleven top-level
fields: `receipt_schema`, `release_version`, `command_name`,
`configuration_fingerprint`, `source_records`, `output`, `checks`,
`optional_checks`, `backend_identity`, `software_identity`, and `fallbacks`.
The receipt records portable source identities and fingerprints, not source
paths.

## Release maps and country coverage

The wheel includes `country-concordance.json`, `item-map.json`, and
`vegetable-oil-scope.json`. Production `import-allocation`, `build-base`,
`build`, and `validate` load those maps by default after `pip install`. `build-base` derives the map
binding after it validates the REX3 country axis, so the raw-input configuration
does not need a map path or a source checkout. The builder validates and hashes
all three, binds them in the final receipt and HDF5 root metadata, and includes
the binding in the configuration fingerprint.

Use `--release-dir RELEASE_DIR` only when an explicit map copy must replace
the packaged maps. That directory must contain all three named files. This
override is useful for a map review or a separately versioned map set; a
normal installation does not need it.

The country concordance covers 189 REX3 country identifiers: 187 are mapped
and 2 are declared unavailable. The unavailable entries are explicit and
validated. For the published 189-country order, `prepare-weights` requires
source rows for the 187 mapped countries, writes zero domestic and bilateral
shares for the two unavailable rows, and rejects source rows that name either
unavailable country. The item map is validated and bound to the package, but
allocation rows have no source item IDs, so the release makes no per-row
item-map-use claim.

## Local outputs

A successful `build` writes these user-owned files:

- `vegetable-oil.h5`, the vegetable-oil-disaggregated REX3 database;
- `vegetable-oil-rebuild-receipt.json`, the final portable receipt;
- `axis-manifest.json`;
- `source-manifest.json`; and
- `validation-report.json`.

`validate` independently checks the database, receipt, HDF5 metadata, source
fingerprints, release-map binding, structural contract, and required checks.
The build is accepted only when required checks pass.

## Sources and terms

REX3 2022 and the needed FAOSTAT trade and crop-production inputs are
user-acquired and never bundled. Review publisher use and reuse terms at
acquisition time. Access does not grant redistribution rights.

USDA Production, Supply and Distribution remains reference-only. UN Comtrade
is reference-only for the proportional `build` route and a user-supplied input
for `build-revised`. No source extract is included in either route's package.

See `release/ATTRIBUTION.md` for publisher links and terms.

## Backends and CuPy

The `numpy` and `cupy-managed` backends remain available for explicit
`test-fixture` calculations. The published production route requires
`hdf5-schur-cupy`, a compatible CuPy installation, and a usable CUDA device.
CuPy is imported only by a selected GPU backend and is not installed by this
package. If the selected GPU backend cannot run, the command stops rather than
switching silently to a CPU backend.

## Checks and package build

Run the builder tests with bytecode and pytest-cache writes disabled:

```bash
env PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests
```

Build package archives into a directory outside the source tree:

```bash
python -m build --sdist --wheel --outdir "$BUILD_DIR"
```

## License

Copyright (c) 2026 Izzu Prawiranegara. This package's source code is available
under the MIT License. The license applies to this package's code and
documentation, not to user-acquired REX3, FAOSTAT, or other source inputs.
