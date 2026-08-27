# Allocation-source import

`import-allocation` converts selected user-acquired FAOSTAT CSV extracts into
the normalized rows consumed by `prepare-weights`. It does not bundle FAOSTAT
data or download data from FAOSTAT.

## Prepare the two source extracts

Use the normalized CSV member in each official FAOSTAT bulk download. The
importer reads the files row by row and selects 2022 crop-production records
with `Production` and unit `t`, plus detailed-trade records with `Export
Quantity` and unit `t`.

| Extract | Required source columns |
|---|---|
| Crop production | `Area Code`, `Item Code`, `Element`, `Year`, `Unit`, `Value` |
| Detailed trade | `Reporter Country Code`, `Partner Country Code`, `Item Code`, `Element`, `Year`, `Unit`, `Value` |

`Flag` is optional. Current FAOSTAT descriptive columns such as `Area`,
`Item`, `Element Code`, and `Year Code` are accepted but not used for the
allocation calculation. Other headers stop the import until they are reviewed
and added to the supported source contract.

Do not pre-filter the official bulk files. The importer selects mapped country
codes and included item codes from the packaged maps. The two unavailable
country entries have no FAOSTAT area codes and are omitted from the selected
rows. Detailed-trade items use FAOSTAT item codes, not HS headings.

## Run the importer

Use the country names in the exact published country-concordance order.

```text
rex3-vegetable-oil import-allocation --trade-source TRADE_SOURCE.csv --production-source PRODUCTION_SOURCE.csv --output-dir ALLOCATION_DIR
```

The command writes these local files:

- `trade-allocation.csv`;
- `production-allocation.csv`; and
- `allocation-import-receipt.json`.

Omit `--countries` to use the full published country order. Supply an ordered
comma-separated subset only for a scoped review.

The receipt records source identifiers, source-file basenames, SHA-256 hashes,
release-map bindings, selected fields, row counts, observed flags, and output
artifact names. It does not record a source or output path.

Run `prepare-weights` against the two normalized CSV files:

```text
rex3-vegetable-oil prepare-weights --trade ALLOCATION_DIR/trade-allocation.csv --production ALLOCATION_DIR/production-allocation.csv --countries COUNTRY_1,COUNTRY_2 --output WEIGHTS.json
```

## Coverage rule

The importer writes an explicit zero for a selected item that is absent inside
an otherwise observed country or bilateral pair. Records outside the declared
country, item, year, element, and unit selection are ignored. It stops if a
mapped country has no positive crop-production total, or if an ordered
mapped-country pair has no positive trade total. It also stops for a malformed
selected value, a duplicate selected observation, or an unsupported source
header.

There is no uniform allocation share, country-average share, partner-pair
substitution, or secondary source. Crop-production shares are applied to both
published target parent sectors for domestic allocation. Trade shares are
applied to both published target parent sectors for bilateral allocation.

## Sources

Food and Agriculture Organization of the United Nations (2026). *Crop
production, yield, harvested area (Global, National - Annual) — FAOSTAT*.
https://data.fao.org/catalog/iso/d24a448b-3b62-4c09-8c1d-4a39bb599876.

Food and Agriculture Organization of the United Nations (2026). *Detailed
trade matrix (Global, National - Annual) — FAOSTAT*.
https://data.fao.org/catalog/dataset/955a7b61-ce56-4a04-adf5-61a3012eec84.
