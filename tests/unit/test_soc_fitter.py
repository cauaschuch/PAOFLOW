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

    def test_elk_selection_and_units(self):
        data = '0 -1\n1 -2\n\n0 0.5\n1 0.25\n\n0 0\n1 1\n\n0 2\n1 3'
        with patch.object(soc, 'open', return_value=StringIO(data), create=True):
            bands = soc.read_elk_bands('BAND.OUT', 2, [1, 3])
        expected = np.array([[0.5, 0], [0.25, 1]]) * 27.211386 - 2
        np.testing.assert_allclose(bands, expected)
        with patch.object(soc, 'open', return_value=StringIO(data), create=True):
            with self.assertRaisesRegex(ValueError, 'Invalid Elk band range'):
                soc.read_elk_bands('BAND.OUT', 0, [2, 5])

    def test_qe_defaults(self):
        fit = self.make_fit()
        np.testing.assert_array_equal(fit.FR_bands, [[-5, 1, 3], [-5, 2, 0]])
        self.assertFalse(fit.renorm_EF)
        self.assertEqual(fit._split_params([0.1, 0.2]), ([0.1, 0.2], 0.0))

    @patch.object(soc.plt, 'savefig')
    def test_joint_elk_fit_and_final_plot(self, savefig):
        pao = Mock()
        pao.data_controller.data_dicts.return_value = (
            {'configuration': {'Gd': ['5D', '4F']}, 'my_eigsmat': np.array([[[-1]], [[0]]])},
            dict(nelec=6, bnd=1, nawf=2),
        )
        data = '0 -1\n1 -1\n\n0 0\n1 1\n\n0 1\n1 0'

        def trial(values):
            (xi,) = values
            return np.array([[0, -20, -19, 0.5 + xi, -10], [1, -20, -19, -10, 1.0 - xi]])

        self.addCleanup(soc.plt.close, 'all')
        with (
            patch.object(soc, 'open', return_value=StringIO(data), create=True),
            patch.object(soc, 'calc_1st_bnd', return_value=2),
            patch.object(soc.soc_fitter, 'run_paoflow_soc', side_effect=trial),
            patch.object(soc.plt, 'close') as close,
        ):
            fit = soc.soc_fitter(
                pao, 'BAND.OUT', orb={'Gd': ['4F']}, N_extra_bands=-2,
                DFT_code='Elk', shift_DFT_bands=[1, 3], renorm_EF=True,
            )
        np.testing.assert_array_equal(fit.fit_mask, [[True, False], [False, True]])
        np.testing.assert_allclose(fit.soc_strengh_dict['Gd'], [0, 0, 0.25], atol=1e-5)
        self.assertAlmostEqual(fit.delta_EF, 0.75, places=5)
        figure = close.call_args.args[0]
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), [0, -10.75], atol=1e-5)

    def make_shifted_elk_fit(self, window, **options):
        pao = Mock()
        pao.data_controller.data_dicts.return_value = (
            {'configuration': {'Gd': ['4F']}, 'my_eigsmat': np.array([[[-2]], [[0]]])},
            dict(nelec=14, bnd=1, nawf=2, Efermi=5),
        )
        data = '\n\n'.join(f'0 {i / 100}\n1 {i / 100}' for i in range(20))
        with (
            patch.object(soc, 'open', return_value=StringIO(data), create=True),
            patch.object(soc, 'calc_1st_bnd', return_value=2),
            patch.object(soc, 'fit_soc_strength'),
            patch.object(soc, 'plot_final_bands'),
        ):
            return soc.soc_fitter(
                pao, 'BAND.OUT', orb={'Gd': ['4F']}, N_extra_bands=-2,
                DFT_code='Elk', shift_DFT_bands=window, renorm_EF=True, **options,
            )

    def test_shifted_elk_empty_cutoff_reports_diagnostics(self):
        with patch('sys.stdout', new_callable=StringIO) as output:
            with self.assertRaisesRegex(ValueError, 'No reference DFT points'):
                self.make_shifted_elk_fit([8, 18])
        for message in (
            'reference (2, 20)', 'selected (2, 10)', 'Selected energy range',
            'Projectability cutoff 0 eV', 'Accepted fitting points 0/20',
        ):
            self.assertIn(message, output.getvalue())

    def test_shifted_elk_without_cutoff(self):
        fit = self.make_shifted_elk_fit([8, 18], projectability_cutoff=False)
        np.testing.assert_array_equal(fit.fit_mask, np.ones((2, 10), dtype=bool))
        selected = fit.FR_bands[:, fit.reference_window]
        np.testing.assert_allclose(selected[0], np.arange(8, 18) * 27.211386 / 100)
        with self.assertRaisesRegex(ValueError, 'Expected 10 PAOFLOW bands, got 9'):
            self.make_shifted_elk_fit([8, 17], projectability_cutoff=False)
