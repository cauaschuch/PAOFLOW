from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import PAOFLOW.SocFitter as soc


class TestSocCutoff(TestCase):
    def make_fit(self, bnd=1, nawf=3, cutoff=1):
        pao = Mock()
        eigs = np.array([[[-4, -3], [-2, -1]], [[4, 3], [2, cutoff]], [[6, 7], [8, 9]]])
        pao.data_controller.data_dicts.return_value = (
            {'my_eigsmat': eigs},
            dict(nelec=3, bnd=bnd, nawf=nawf, shift=20, Efermi=8),
        )
        bands = StringIO('0 0\n1 0\n\n0 6\n1 7\n\n0 8\n1 5\n')
        with (
            patch.object(soc, 'open', return_value=bands, create=True),
            patch.object(soc, 'soc_mask', return_value=({}, {})),
            patch.object(soc, 'calc_1st_bnd', return_value=1),
            patch.object(soc, 'fit_soc_strength'),
            patch.object(soc, 'plot_final_bands'),
        ):
            return soc.soc_fitter(pao, 'bands.dat', fermi_level=5)

    @patch.object(soc.plt, 'savefig')
    def test_fixed_reference_points(self, savefig):
        fit = self.make_fit()
        self.addCleanup(soc.plt.close, 'all')
        np.testing.assert_array_equal(fit.fit_mask, [[True, False], [False, True]])
        fit.run_paoflow_soc = Mock(side_effect=[
            np.array([[0, 9, 3, -8], [1, 9, -7, 1]]),
            np.array([[0, 9, 0, 10], [1, 9, 20, -3]]),
        ])
        self.assertEqual(fit.band_error([0.1], fit.FR_bands), 2.5)
        self.assertEqual(fit.band_error([0.2], fit.FR_bands), 5)

    def test_all_projectable_uses_previous_band(self):
        fit = self.make_fit(bnd=2, nawf=2)
        np.testing.assert_array_equal(fit.fit_mask, [[True, False], [False, True]])

    def test_empty_selection(self):
        with self.assertRaisesRegex(ValueError, 'No reference DFT points'):
            self.make_fit(cutoff=-1)
