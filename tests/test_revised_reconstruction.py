"""Country-local reconstruction ledger regression using synthetic transactions."""

import numpy as np

from rex3_vegetable_oil_builder.revised.reconstruction import R3CountryInput, run_country


def test_crude_assignment_and_reconstruction_ledger_close_per_oil():
    sectors = ("Other manufacturing", "Processing vegetable oils and fats")
    source_z = np.zeros((2, 5, 2), dtype=float)
    source_z[1, 0, 0] = 10.0
    source_y = np.zeros((2, 5), dtype=float)
    forms = [{
        "exporter_m49": "002", "importer_m49": "001", "oil_type": "palm",
        "fallback_level": "importer_pair", "s_crude": 0.5, "s_refined": 0.5,
    }]
    inp = R3CountryInput(
        country="A", importer_m49="001", origin_labels=("A", "B"), origin_m49=("001", "002"),
        parent_sector_labels=sectors, form_rows=forms, source_z_s39=source_z,
        source_y_s39=source_y, baseline_x=np.array([100.0, 100.0]),
        baseline_va=np.array([90.0, 100.0]), column_gap=np.zeros(2),
        s39_parent_index=1, s39_child_output=np.array([100.0, 0.0, 0.0, 0.0, 0.0]),
        phi_base=np.array([10.0, 0.0, 0.0, 0.0, 0.0]),
        domestic_energy_purchases=np.array([10.0, 0.0]), energy_row_indices=(0,),
        nu=0.05, markup_by_oil=np.full((2, 5), 0.2), crude_imports_mio_eur=5.0,
    )
    result = run_country(inp, nu_scenario="S-E", mu_case="build")
    np.testing.assert_allclose(result.M, result.V_exch + result.V_diag + result.A + result.U, atol=1e-8, rtol=1e-10)
    assert result.M[0] == 5.0
    assert result.ledger.rows
    np.testing.assert_allclose(result.crude_intake_post, result.crude_intake_pre + result.j_in.sum())
