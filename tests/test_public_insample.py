"""Input, configuration and diagnostic checks for the in-sample entry point."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.run_insample import (
    JOINT_EPOCHS,
    RETURN_COLUMN,
    ROOT,
    TWO_STEP_EPOCHS,
    configuration,
    main,
    prepared_quantiles,
    read_sample,
    select_architecture,
)

from src.insample_architecture import WarmStartAudit


class PublicInSampleTests(unittest.TestCase):
    def test_fitting_sample_excludes_held_out_returns(self):
        with TemporaryDirectory() as folder:
            data = Path(folder) / "returns.csv"
            data.write_text(
                f"Date,{RETURN_COLUMN}\n"
                "2003-12-31,not_a_return\n"
                "2004-01-02,1.25\n"
                "2015-12-31,-0.25\n"
                "2016-01-04,2.0\n"
                "2019-12-31,0.5\n"
                "2020-01-02,not_a_return\n"
            )
            frame, periods = read_sample(data, "2004-01-01", "2015-12-31", "2019-12-31")
            np.testing.assert_array_equal(frame[RETURN_COLUMN], [1.25, -0.25, 2.0, 0.5])
            self.assertEqual(frame.Sample.tolist(), ["training", "training", "validation", "validation"])
            self.assertEqual([periods[k]["n_obs"] for k in ("training", "validation", "fitting", "test")], [2, 2, 4, 1])

    def test_bundled_data_and_default_protocol(self):
        data = ROOT / "data" / "sp500_intraday_daily_returns.csv"
        frame, periods = read_sample(data, "2004-01-01", "2015-12-31", "2019-12-31")
        self.assertEqual(periods["training"]["n_obs"], 3016)
        self.assertEqual(periods["validation"]["n_obs"], 1006)
        self.assertEqual(periods["fitting"]["n_obs"], 4022)
        self.assertEqual(periods["test"]["n_obs"], 1610)
        self.assertEqual(frame.Date.max(), pd.Timestamp("2019-12-31"))
        config = configuration()
        self.assertEqual(config.boundary_threshold, 0.01)
        self.assertEqual(TWO_STEP_EPOCHS, (30, 200))
        self.assertEqual(JOINT_EPOCHS, 30)
        self.assertEqual(config.two_step_max_epochs, 1000)
        self.assertEqual(config.one_step_max_epochs, 1000)
        output = StringIO()
        with redirect_stdout(output):
            main(["--check-data"])
        self.assertIn('"n_obs": 4022', output.getvalue())

    def test_invalid_dates_rejected(self):
        with TemporaryDirectory() as folder:
            data = Path(folder) / "returns.csv"
            data.write_text(
                f"Date,{RETURN_COLUMN}\n"
                "2004-01-02,1\n2016-01-04,2\n2015-12-31,3\n"
            )
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                read_sample(data, "2004-01-01", "2015-12-31", "2019-12-31")

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as folder:
            sentinel = Path(folder) / "saved.txt"
            sentinel.write_text("original")
            with self.assertRaises(FileExistsError):
                main(["--output-dir", folder, "--device", "cpu"])
            self.assertEqual(sentinel.read_text(), "original")

    def test_selection_writes_candidate_scores_and_records_failures(self):
        data = pd.DataFrame({"Sample": ["training", "training", "validation"], RETURN_COLUMN: [1., -1., .5]})

        def candidate_two(spec, *args, **kwargs):
            if spec.key == "A5":
                raise RuntimeError("Candidate failed")
            return SimpleNamespace(
                best_validation_predictive_mean_nll=0.8 if spec.key == "A3" else 1.0,
                selected_epoch=30, selected_record={"boundary_valid": True},
                history=[{"epoch": 30}], model=None,
                gas_fit=SimpleNamespace(parameters={"omega": 0., "alpha": .1, "beta": .95}),
            )

        def candidate_one(model, *args, spec, **kwargs):
            return SimpleNamespace(
                best_validation_predictive_mean_nll=0.8 if spec.key == "A3" else 1.0,
                selected_epoch=20, selected_record={"boundary_valid": True},
                history=[{"epoch": 20}], model=None,
            )

        audit = WarmStartAudit("test", True, True, True, "hash", "hash", 0., True, 0.)
        module = "scripts.run_insample"
        with (
            TemporaryDirectory() as folder,
            patch(f"{module}.select_two_step_with_predictive_validation", candidate_two),
            patch(f"{module}.select_one_step_with_predictive_validation", candidate_one),
            patch(f"{module}.make_warm_started_joint_model", return_value=(None, audit)),
            patch(f"{module}.save_score_model"), patch(f"{module}.save_joint_gas_nn"),
            redirect_stdout(StringIO()),
        ):
            output = Path(folder)
            metadata = {}
            select_architecture(data, configuration(), "cpu", output, metadata)
            selection = json.loads((output / "selected_architecture.json").read_text())
            self.assertEqual(selection["selected_architecture_id"], "A3")
            table = pd.read_csv(output / "architecture_selection.csv")
            self.assertEqual(len(table), 5)
            self.assertEqual(table.loc[table.architecture_id.eq("A5"), "candidate_status"].item(), "failed")
            self.assertEqual(len(metadata["candidate_failures"]), 1)
            self.assertFalse((output / "model_summary.csv").exists())

    def test_prepared_density_quantiles_include_analytical_tails(self):
        # The finite integration grid excludes the outermost probabilities
        # for this Laplace density with an analytic inverse CDF.
        x = np.linspace(-2., 2., 4001)
        density = SimpleNamespace(boundary=2., mean=0., scale=1.,
                                  score=np.sign(x), logpdf=-np.abs(x)-np.log(2.))
        probability = np.array([.01, .25, .5, .75, .99])
        expected = np.where(probability < .5, np.log(2*probability),
                            -np.log(2*(1-probability)))
        np.testing.assert_allclose(prepared_quantiles(density, probability), expected, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
