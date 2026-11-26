# Reproduce the revised refining scenario

## What this route reproduces

The `build-revised` command consumes these supplied files and the explicitly selected software/backend. It does not download source data, generate the retained allocation tensors, or use a previously split HDF5. The older proportional `build`, `import-allocation`, and `prepare-weights` commands do not prepare this revised input bundle.

This is a retained-input reproduction boundary. Re-downloading current public datasets does not establish that they match the historical vintages used to prepare the supplied tables and tensors. To claim fresh-upstream regeneration, independently rebuild every prepared input from its publisher data, document its derivation and coverage, and hash the resulting files. Neither route silently replaces missing values with zero.

The scenario expands the source sectors `Cultivation of oil seeds` and `Processing vegetable oils and fats` to five oil groups in this exact order: **palm, soybean, sunflower, rapeseed, other**. Palm includes palm-kernel products. Source country order is read from the HDF5 and must match both country axes of every tensor. Other sectors retain their source order. Transactions and output keep the source account's 2022 million-EUR basis; rows of direct accounts F and Q retain their source units (Cabernard et al. 2024).

The calculation suppresses Former USSR rows and columns, including final demand and direct accounts. It recomputes output as intermediate sales plus final demand. F and Q retain their separate source-parent discrepancies; child value added is calculated from child output minus routed purchases minus the allocated discrepancy. The detailed equations, reconstruction choices, transferred coefficients and limits are stated in the companion methodology.

## Prepare the eleven inputs

The configuration must declare exactly the eleven names below. Each declaration has exactly two fields: a user-selected `path` and the lowercase hexadecimal SHA-256 digest of that file. The relative filenames shown here are example configuration references, not provenance records; choose filenames and locations that suit the run. A relative path resolves from the directory containing the configuration file.

| Configuration name | File | Role |
|---|---|---|
| `source_h5` | HDF5 | The unsplit 2022 REX3 account. |
| `old_tensor_npz` | NumPy NPZ | Baseline processing allocation vectors used for source projection and domestic composition vectors used where child accounts need fallback shares. It is not a previously split matrix. |
| `revised_tensor_npz` | NumPy NPZ | Retained bilateral allocation vectors and fallback levels; the build recalculates the specified extraction branches from the supplied exposure and FAOSTAT observations. |
| `trade_csv` | CSV | Retained 2022 bilateral UN Comtrade trade records used to rebuild crude-value weights and country-side trade inputs. |
| `status_json` | JSON | Retained World crude/refined unit values by HS6 code and trade side. |
| `world_csv` | CSV | Retained 2022 World trade records for product weights and fallback calculations. |
| `form_bridge_csv` | CSV | Crude/refined monetary shares and the source-level/fallback information used to reproduce each basket. |
| `country_mapping_csv` | CSV | Mapping from every REX3 country label to its three-digit UN M49 code. |
| `crosswalk_csv` | CSV | Included HS6 products, oil group, processing-parent membership and crude/refined classification. |
| `fao_observations_json` | JSON | Supplied 2022 FAOSTAT observations used for the declared crop transformation-ratio chains. |
| `crop_exposure_csv` | CSV | Country/crop production amounts and their allocation to the five oil groups. |

The `.npz` files must be readable without Python pickle objects. Their country axes use the exact `source_h5` country-label order, and their last axis uses the oil order above.

- `old_tensor_npz` must contain `W_s39` shaped `(n, n, 5)` (source country, destination country, oil), plus `D_s5` and `D_s39`, each shaped `(n, 5)` (source country, oil). For baseline processing typing, `W_s39` supplies the bilateral origin-to-destination weights; the projection substitutes `D_s39` on the domestic diagonal. The domestic vectors also supply fallback composition when a child split is inactive or not routed.
- `revised_tensor_npz` must contain `W_s5` and `W_s39`, each shaped `(n, n, 5)`; `D_s5` and `D_s39`, each shaped `(n, 5)`; `lvl_s5` shaped `(n, n)`; and `Dlvl_s5` shaped `(n,)`. `W_s39` and `D_s39` provide the revised processing allocation vectors. The S5 fallback-level arrays determine which cultivation branches can be corrected. Fallback-level value 4 identifies L4 branches; a foreign level-3 branch is updated when its domestic level is 4. The build changes only foreign L4 vectors, domestic L4 vectors, and foreign L3 vectors that inherit a corrected domestic L4 vector. Other tensor branches remain as supplied. The retained tensors are model inputs, not regenerated from the trade CSVs.

`source_h5` must have `/mrio_data/Z/values` with square dimensions `(n × s, n × s)`, `/mrio_data/Y/values` shaped `(n × s, n)`, and the ordered country and parent-sector labels in the Z index datasets. It must include the Former USSR country and both named parent sectors above. It must also contain F and Q `values` with one column for each source country-sector account and `row_labels` that identify the `Value added [Mio Euro]` row. `n` and `s` come from the HDF5 axes; do not reorder them to fit a tensor.

### CSV and JSON columns

The loader uses these columns directly. Preserve country and HS6 identifiers as text with leading zeroes. The trade files are 2022 selections; their schema has no year column, and all rows supplied are read.

| Input | Required columns or fields | Meaning and preparation |
|---|---|---|
| `trade_csv`, `world_csv` | `reporter_m49`, `partner_m49`, `hs6`, `flow`, `primary_value_usd` | UN M49 reporter and partner, six-digit product, `import` or `export` flow, and primary trade value in USD. Provide the relevant crude products and their retained 2022 record scope. The bilateral file is indexed at importer-pair and mirror-pair levels; the World file supplies World totals and product data. |
| `form_bridge_csv` | `exporter_m49`, `importer_m49`, `oil_type`, `fallback_level`, `crude_numerator_usd`, `s_crude`, `s_refined` | One exporter/importer/oil basket. `oil_type` is one of the five named groups. For a positive `crude_numerator_usd`, `fallback_level` must be `importer_pair`, `mirror_pair`, `importer_total`, or `mirror_total`; the selected trade records must sum to that USD numerator. `s_crude` and `s_refined` are nonnegative monetary shares in the included processing basket and must sum to no more than one. Blank shares mean no usable product-form evidence, not a measured zero share. Optional source columns such as `c_oil_status`, `s_cake` or `s_other` may be retained, but the current route does not run the cake-first sensitivity. |
| `country_mapping_csv` | `rex3_country_name`, `m49_code` | Exactly one mapping row per REX3 country label. Supply three-digit UN M49 codes, preserving leading zeroes. A missing mapping cannot provide a usable country identity for the calculation. |
| `crosswalk_csv` | `hs6`, `parent_sector`, `disposition`, `hs_nomenclature`, `oil_type` | Use `S39` for included vegetable-oil processing entries, `include` for included products, and one of the five oil names. Included crude entries must use these supported crude/refined pairs: 150710→150790, 150810→150890, 151010→151090, 151110→151190, 151211→151219, 151221→151229, 151311→151319, 151321→151329, 151411→151419, 151491→151499, 151511→151519, and 151521→151529. Assign each crude/refined pair to the oil group required by the retained crosswalk. Each oil group needs at least one included crude code. The code uses `hs6` and pairs these codes directly. |
| `crop_exposure_csv` | `country`, `faostat_country`, `crop`, `oil`, `production_t`, `seed_cotton_allocation` | `country` is the REX3 label; `faostat_country` is the FAOSTAT area name; `crop` identifies the crop chain; `oil` is its destination group; `production_t` is 2022 production in tonnes; and `seed_cotton_allocation` is the declared allocation fraction (0–1), with 1 used when no transfer applies. Each row is a production contribution. Do not duplicate a country/crop contribution. Unsupported crop names are recorded as unquantified omissions, not assigned to an oil by the software. |
| `fao_observations_json` | Root object with an `observations` array. Each record requires `dataset`, `area`, `item_code`, `element_code`, `value`, `unit`; include `year` and the publisher's `flag` when supplied. | Use exact dataset labels `SUA` and `QCL`; `value` is numeric and `unit` is `t`. `area` must match `faostat_country` or `World`. The build uses 2022 observations, checks duplicate area/item/element records in each selected dataset, and retains flags in calculation details. Flags do not turn estimates into observations. |
| `status_json` | Root object with `world_unit_values`; for each crude HS6 code in the crosswalk and its paired refined code, include `export` and `import` objects with positive finite `value_usd` and `net_weight_kg`. | These are the retained 2022 World unit-value inputs. The code derives a side-specific refined/crude unit-value ratio from trade value per kilogram. A missing side is unavailable, not zero; the calculation stops if there is no priced World product for an oil and side. Do not add `historical_satellite_targets` to this object. |

FAOSTAT extraction ratios are derived from named 2022 item/element pairs. Numerator divided by denominator gives a tonnes-per-tonne accounting ratio; linked ratios are multiplied for coconut. The implementation searches the country first, then World for an unavailable link. It uses only finite positive quantities with numerator no greater than denominator. A missing or unusable link remains an omission. Crop-equivalent contributions are production tonnes multiplied by the declared allocation fraction and the selected ratio chain. Oil-group weights divide each group's available contributions by the total available contributions. Thus a partial composition is based on available contributions only. If no positive contribution can be used, the retained no-data composition assumption remains; the program does not substitute zero weights.

For trade markup, product unit values require both crude and refined value and net mass for each reporting side. The code applies the physical yield/co-product factor before crude-value weighting. It uses the midpoint of the export-side and import-side weighted factors. A country pair without a usable pair-level crude basket uses the World markup; it does not convert missing source unit values into zero. These source selections do not establish that a new download reproduces the retained source vintage.

## Configuration

Use the exact configuration keys and input names below. Replace every example path with a user-selected reference and each digest placeholder with the SHA-256 of that exact file. The example filenames are local configuration references only; they do not identify an upstream source. Output must be a new directory that does not exist and must not overlap the configuration or any input.

```json
{
  "inputs": {
    "source_h5": {"path": "inputs/source-2022.h5", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "old_tensor_npz": {"path": "inputs/baseline-tensor.npz", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "revised_tensor_npz": {"path": "inputs/revised-tensor.npz", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "trade_csv": {"path": "inputs/comtrade-bilateral-2022.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "status_json": {"path": "inputs/comtrade-world-unit-values-2022.json", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "world_csv": {"path": "inputs/comtrade-world-2022.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "form_bridge_csv": {"path": "inputs/product-form-bridge-2022.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "country_mapping_csv": {"path": "inputs/country-mapping.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "crosswalk_csv": {"path": "inputs/oil-crosswalk-2022.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "fao_observations_json": {"path": "inputs/fao-observations-2022.json", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"},
    "crop_exposure_csv": {"path": "inputs/crop-exposure-2022.csv", "sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS"}
  },
  "output_dir": "run-2022-revised",
  "backend": "cupy-managed",
  "rows_per_block": 512,
  "minimum_free_bytes": 60000000000,
  "inverse_minimum_free_bytes": 47000000000
}
```

`backend` is required and must be exactly `numpy` or `cupy-managed`. NumPy runs on CPU. `cupy-managed` requires an installed, working CuPy CUDA environment; it uses CUDA managed memory. The selected backend is mandatory. If it cannot run, the command stops rather than switching to another backend.

Every input digest is checked before a build begins, and the receipts bind the run to those input hashes without recording input paths. `rows_per_block` is a positive integer and defaults to 512. `minimum_free_bytes` is a nonnegative integer; the default build preflight requires 60,000,000,000 free bytes beside the output. `inverse_minimum_free_bytes` defaults to 47,000,000,000 free bytes in the output directory before inversion. These are stopping thresholds, not promises of peak disk or memory use.

The inverse `split` defaults to half the matrix dimension, rounded down. If set, it must be an integer strictly inside the matrix dimension. For dimensions above 1,024, it must also fall within the configured split-fraction interval; defaults are `minimum_split_fraction: 0.1` and `maximum_split_fraction: 0.9`. The inverse zero guard measures the fraction of output cells with `x` at or below 0.001 million EUR. Its defaults accept the range 0 through 1; optional `minimum_zero_fraction` and `maximum_zero_fraction` must satisfy `0 ≤ minimum ≤ maximum ≤ 1` and contain the measured fraction. These guards do not turn missing source data into zeros.

`tile_dimension` and `leaf_dimension` are accepted configuration fields but are not used by the current revised workflow. Setting them does not tune or change this calculation. Omit them unless another version of the package documents a runtime effect.

## Run the three stages

Run the stages in order with the same configuration and output directory:

```text
rex3-vegetable-oil build-revised --config revised-config.json --stage build
rex3-vegetable-oil build-revised --config revised-config.json --stage inverses
rex3-vegetable-oil build-revised --config revised-config.json --stage validate
```

The `build` stage verifies all eleven file digests and the source axes before it creates the selected output directory. It writes `vegetable-oil.h5` with Z, Y, x, F, Q, A, B and S; `revised-build-receipt.json`; and `satellite-dispositions.json`. The build receipt uses schema `revised-scenario-run-1`. It is separate from the proportional builder's receipts and explicitly identifies this as a non-legacy production schema.

The `inverses` stage checks the build receipt and the pre-inverse HDF5 digest, then writes fresh L = (I − A)⁻¹ and G = (I − B)⁻¹ into that HDF5. It checks all-cell identity residuals, inverse minima and the retained sum screen, with up to two residual refinements. It writes `inverse-receipt.json` under schema `revised-inverse-run-1`. The `scratch` directory is inside the selected output. Successful Schur steps remove their temporary spill files; the directory tree remains, and an interrupted or failed run can leave spill files. Keep the complete output directory and receipts while diagnosing a failed stage.

The `validate` stage independently checks the input and output hashes, axis order, account identities, F/Q source-gap allocations, direct-account proxies, and both inverse residuals. It writes `revised-validation-report.json` under schema `revised-scenario-validation-1`. A failed stage must be resolved before the next stage. For another attempt, select a new output directory; an existing output is not reused.

The revised scenario receipt is not the proportional builder receipt and does not make the resulting HDF5 an accepted input to the separate oil-split SPA application. No application migration is part of this run.

## External sources

The package code and documentation describe an executable retained-input calculation. Scientific interpretation remains conditional on supplied allocation tensors, accounting-ratio proxies, transferred refining coefficients, the domestic non-feedstock purchase recipe, and allocated source-parent direct accounts. A complete fresh public regeneration of every retained input is a separate task.

## Bibliography

Cabernard, L., Pfister, S. and Hellweg, S. (2024). *Resolved Exiobase version 3 (REX3).* Zenodo. https://doi.org/10.5281/zenodo.10354283.

Edwards, R., O’Connell, A., Padella, M., Giuntoli, J., Koeble, R., Bulgheroni, C., Marelli, L. and Lonza, L. (2019). *Definition of input data to assess GHG default emissions from biofuels in EU legislation. Version 1d – 2019.* Publications Office of the European Union. https://doi.org/10.2760/69179.

FAO (2017). *Guidelines for the Compilation of Food Balance Sheets.* https://openknowledge.fao.org/server/api/core/bitstreams/f80bc794-2b23-40d0-8a0d-886229f3fcc7/content.

FAO (n.d.). *FAOSTAT.* https://www.fao.org/faostat/en/#data.

UN Statistics Division (n.d.). *UN Comtrade Database.* https://comtradeplus.un.org/.

Yung, C.L., Subramaniam, V. and Yusoff, S. (2020). Life cycle assessment for palm oil refining and fractionation. *Journal of Oil Palm Research* 32(2), 341–354. https://doi.org/10.21894/jopr.2020.0029.
