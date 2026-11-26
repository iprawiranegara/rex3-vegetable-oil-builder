# Revised refining scenario methodology

## Scope and accounting basis

The revised calculation splits the 2022 REX3 oilseed-cultivation and vegetable-oil-processing sectors into palm, soybean, sunflower, rapeseed and other oils. Palm includes palm-kernel products. Transactions and output retain the source account's million-EUR valuation; each direct-account row retains its own unit (Cabernard et al. 2024).

The calculation starts from an unsplit REX3 account and user-supplied allocation tensors, trade records and commodity mappings. These are retained upstream model inputs. Reproducing from them does not demonstrate that a new download reproduces their historical vintages. The older proportional `build` command and its allocation importer remain a different calculation.

Former USSR rows and columns, including final demand and direct accounts, are structurally suppressed. Output is recomputed from intermediate sales plus final demand. Native source discrepancies are retained separately for F and Q: for account n, gap_n = output − intermediate purchases − value_added_n. The reconstruction allocates these discrepancies rather than forcing the original accounts to close.

## Extraction-based fallback composition

Higher-priority bilateral trade and direct-physical branches retain their supplied values. The extraction correction applies to foreign cultivation L4 vectors, domestic L4 vectors and foreign L3 vectors that inherit a corrected domestic L4 vector.

For country c and crop k, the oil-equivalent contribution is crop_production_ck × allocation_ck × extraction_ck. Crop production is in 2022 tonnes. Allocation is the declared seed-cotton transfer where relevant and one elsewhere. Extraction is the product of transformation ratios, each dividing a named product-production quantity by the corresponding processed-input quantity, in tonnes. Coconut uses coconut-to-copra and copra-to-oil links. Palm uses oil production divided by fruit production; other specified transformations use Supply Utilization Account production divided by processed input. Country ratios take priority, followed by World ratios when the country link is unavailable (FAO 2017; FAO n.d.).

Each oil-group weight is its sum of available contributions divided by the sum across available groups. Unavailable contributions remain named omissions. A partial composition therefore has an available-component denominator. Where no positive usable contribution exists, the supplied no-data composition remains. FAO accounting ratios and the seed-cotton transfer are proxies, not measured extraction yields; source flags and the numerator/denominator records belong with the local calculation evidence.

## Crude assignment and reconstruction

Crude-form shares are monetary shares of the included processing basket, including cake. They do not measure physical oil throughput. For each foreign origin, destination and oil, the supplied crude share acts on eligible positive purchases and final demand. Existing processing-sector purchases, exempt buyers and signed flows retain their specified treatment (UN Statistics Division n.d.).

Assigned crude first exchanges with foreign refined-oil purchases by the destination processor. The exchange sends crude to processing and refined products to the buyers that surrendered crude, preserving transaction value. Remaining crude may use positive pooled domestic own-use capacity, proportional to outstanding oil amounts. Signed own-use is preserved. These value-neutral amounts are V_exch and V_diag.

Further reconstruction requires the processing regime and source-column closure conditions to pass. The closure screen is one percent of processing output; it is separate from the final numerical tolerance. Customs USD converts to million EUR as USD / 1.053 / 1,000,000, the retained rounded 2022 exchange convention. Each oil preserves assigned_crude = V_exch + V_diag + reconstructed_crude + unresolved_crude. Unresolved crude remains visible when the reconstruction is infeasible.

## Refining value bridge and additional purchases

For crude product k and reporting side, let R_k be the World refined-to-crude unit-value ratio. Each unit value is trade value divided by net mass. Let c_k be crude tonnes per refined tonne, h_k coproduct tonnes per refined tonne and r_k coproduct price divided by refined-oil price. The output-value factor is f_k = R_k(1 + h_k r_k)/c_k; markup is f_k − 1. Trade price ratios reflect baskets, not matched refinery cost observations.

Palm uses c = 1.055 and h = 0.04903 from six Malaysian refineries surveyed over 2013–2017. The coproduct price-ratio proxy is 0.80496, based on the reported historical PFAD and RBD prices (Yung et al. 2020: Tables 1–2). Soybean uses 1.0256, sunflower uses 1.0256 × 1.0101 and rapeseed uses 1.0246. These seed-oil mass ratios are inferred under the equal-heating-value convention, rather than measured global food-grade refinery budgets (Edwards et al. 2019: Tables 158, 176–177 and 190).

Palm-kernel and coconut transfer palm's crude requirement. Groundnut, cottonseed, mustard, linseed, maize and olive-pomace transfer soybean's. Unquantified coproduct recovery receives no monetary credit. The range 1.0246–1.055 is a cross-process scenario envelope, not a confidence interval for these oils. Oil-specific, boundary-matched mass balances could overturn the transfers.

Product factors are weighted by crude monetary value within the same basket that determined the pair's product-form share. Export and import factors are computed separately; their midpoint is used. Added output is the sum of reconstructed crude values multiplied by the corresponding output-value factors. Applying yields before weighting preserves this product-level identity.

For each domestic non-feedstock supplier j and destination c, b_jc = original processing purchases_jc / original processing output_c. Cultivation and oil-processing feedstock rows are excluded. Additional purchases equal b_jc times total added refinery output; the intermediate share is the sum of these coefficients. The combined crushing/refining purchase vector is a proxy for incremental refinery technology. Foreign incremental inputs are unquantified in this domestic-supply scenario. Marginal domestic suppliers gain output and residual value added without further intermediate purchases; labor and depreciation remain in value added.

Reconstruction requires enough markup to fund this intermediate share and, for intermediate buyers, sufficient recorded value added to fund their markup. Infeasible requests remain unresolved. Processing value-added change is added output minus assigned crude minus additional non-feedstock purchases.

## Child sizing and routing

Processing children use purchase-based sizing with an export-plus-committed-sales floor. For selected input pool p_o, the initial share is p_o/sum(p). A child's surplus over its floor is max(initial_share_o × revised_parent_output − floor_o, 0). Free domestic sales first cover max(p_o − floor_o, 0) where sufficient capacity exists. The remaining free sales follow positive surplus shares. Insufficient capacity retains an explicit infeasibility status and the specified surplus allocation.

Moved crude is a fixed tag in the destination input block. Where output-share targets cannot cover tags, each column target is its tag plus its allocated share of the untagged remainder. Iterative proportional fitting routes residual transactions while preserving row and column margins. Signed or inactive cases retain their specified treatment.

## Direct accounts and numerical checks

F and Q start from published source-parent accounts allocated to oil children. Cultivation uses the initial shares from source-typed sales; processing uses its sized child shares. Non-value-added rows are then multiplied by final child output divided by source-parent output allocated using final realized shares. Initial cultivation shares can differ from final shares after routing, so validation reconstructs the initial allocation separately. No external satellite replacement is injected by this scenario. These are allocated REX3 accounts, not new oil-specific observations (Cabernard et al. 2024).

For each oil child and each direct account, value added equals output minus routed intermediate purchases minus its allocated native source discrepancy. F and Q retain their separate discrepancies. For output above 0.001 million EUR, A_ij = Z_ij/output_j, B_ij = Z_ij/output_i and S_kj = F_kj/output_j; reciprocal coefficients are zero below that threshold. Fresh inverses are L = (I − A)^−1 and G = (I − B)^−1.

Account checks use absolute tolerance 1e−8 plus relative tolerance 1e−12 times the reference scale. Every inverse requires an all-cell maximum absolute identity residual strictly below 1e−8, minimum entry at least −1e−12 and the retained sum screen below 1e6. Residuals are dimensionless. Source hashes, axes and direct-account identities require separate checks; a file digest alone does not establish scientific validity.

The declared retained-input calculation is executable through the separate revised route. Its interpretation remains conditional on transferred refining coefficients, allocated direct accounts and the domestic marginal-supplier closure. Fresh public recovery of every upstream vintage is a separate evidence question.

## Bibliography

Cabernard, L., Pfister, S. and Hellweg, S. (2024). Resolved Exiobase version 3 (REX3). Zenodo. https://doi.org/10.5281/zenodo.10354283.

Edwards, R., O’Connell, A., Padella, M., Giuntoli, J., Koeble, R., Bulgheroni, C., Marelli, L. and Lonza, L. (2019). Definition of input data to assess GHG default emissions from biofuels in EU legislation. Version 1d – 2019. Publications Office of the European Union. https://doi.org/10.2760/69179.

FAO (2017). Guidelines for the Compilation of Food Balance Sheets. https://openknowledge.fao.org/server/api/core/bitstreams/f80bc794-2b23-40d0-8a0d-886229f3fcc7/content.

FAO (n.d.). FAOSTAT. https://www.fao.org/faostat/en/#data.

UN Statistics Division (n.d.). UN Comtrade Database. https://comtradeplus.un.org/.

Yung, C.L., Subramaniam, V. and Yusoff, S. (2020). Life cycle assessment for palm oil refining and fractionation. Journal of Oil Palm Research 32(2), 341–354. https://doi.org/10.21894/jopr.2020.0029.
