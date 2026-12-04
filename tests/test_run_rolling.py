"""Tests for calendar-bounded rolling windows and loss reports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import pandas as pd

from scripts.run_rolling import (
    LOSS_COLUMNS, RETURN_COLUMN, estimation_window, load_data, main, sha256, write_loss_reports,
)
from src.parallel_epoch_rolling import model_labels


class RollingWorkflowTests(unittest.TestCase):
    def test_windows_exclude_forecast_and_later_returns(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "returns.csv"
            source.write_text(f"Date,{RETURN_COLUMN}\n"
                "2018-01-01,100\n2019-12-27,-1\n2019-12-30,2\n"
                "2019-12-31,3\n2020-01-02,4\n2020-01-03,5\n"
                "2020-01-06,not-loaded\n")
            frame, dates, sample = load_data(source, estimation_start="2019-01-01", steps=2)
            self.assertEqual(dates, ["2020-01-02", "2020-01-03"])
            self.assertEqual(sample["window_size"], 3)
            self.assertEqual(len(frame), 5)
            self.assertEqual(estimation_window(frame, dates[0], 3)["return"].tolist(),
                             [-1., 2., 3.])
            self.assertEqual(estimation_window(frame, dates[1], 3)["return"].tolist(),
                             [2., 3., 4.])
            _, dates, sample = load_data(source, estimation_start="2019-01-01",
                start_date="2020-01-03", end_date="2020-01-03", full_run=True)
            self.assertEqual(dates, ["2020-01-03"])
            self.assertEqual(sample["window_size"], 3)

    def test_unsorted_dates_rejected(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "returns.csv"
            source.write_text(f"Date,{RETURN_COLUMN}\n"
                "2019-12-30,1\n2019-12-31,2\n2019-12-31,3\n2020-01-02,4\n")
            with self.assertRaisesRegex(ValueError, "unique and strictly increasing"):
                load_data(source, steps=1)

    def test_existing_namespace_is_not_overwritten(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "returns.csv"
            source.write_text(f"Date,{RETURN_COLUMN}\n"
                "2019-12-30,1\n2019-12-31,2\n2020-01-02,3\n")
            output = root / "outputs" / "existing"
            output.mkdir(parents=True)
            existing = output / "forecasts.csv"
            existing.write_text("previous run")
            with patch("scripts.run_rolling.ROOT", root), patch("sys.argv", [
                 "run_rolling.py", "--data", str(source), "--device", "cpu",
                 "--namespace", "existing", "--steps", "1"]):
                with self.assertRaisesRegex(FileExistsError, "new namespace"):
                    main()
            self.assertEqual(existing.read_text(), "previous run")
            self.assertFalse((root / "checkpoints").exists())

    def test_report_only_uses_existing_forecasts_for_named_period(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "outputs" / "completed"
            output.mkdir(parents=True)
            records = []
            for date_index, date in enumerate(["2020-01-02", "2020-01-03", "2020-01-06"]):
                for index, model in enumerate(model_labels()):
                    records.append(dict(forecast_date=date, model=model,
                        **{metric: float(index + date_index * 10) for metric in LOSS_COLUMNS}))
            forecast_path = output / "forecasts.csv"
            pd.DataFrame(records).to_csv(forecast_path, index=False)
            original_hash = sha256(forecast_path)
            (output / "run_metadata.json").write_text(json.dumps(
                dict(status="completed", forecasts_sha256=original_hash)))
            with patch("scripts.run_rolling.ROOT", root), patch("sys.argv", [
                 "run_rolling.py", "--report-only", "--namespace", "completed",
                 "--report-period", "first:2020-01-02:2020-01-03"]):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            means = pd.read_csv(output / "periods" / "first" / "mean_losses.csv")
            self.assertEqual(means[LOSS_COLUMNS[0]].tolist(), list(range(5, 11)))
            self.assertEqual(original_hash, sha256(forecast_path))
            self.assertFalse((root / "checkpoints").exists())

    def test_check_data_creates_no_artifacts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "returns.csv"
            source.write_text(f"Date,{RETURN_COLUMN}\n"
                "2019-12-30,1\n2019-12-31,2\n2020-01-02,3\n")
            with patch("scripts.run_rolling.ROOT", root), patch("sys.argv", [
                 "run_rolling.py", "--data", str(source), "--check-data", "--steps", "1"]), patch("builtins.print") as display:
                main()
            self.assertEqual(json.loads(display.call_args.args[0])["sample"]["window_size"], 2)
            self.assertFalse((root / "outputs").exists())
            self.assertFalse((root / "checkpoints").exists())

    def test_loss_summary_defers_mcs_for_short_sample(self):
        with TemporaryDirectory() as folder:
            records = []
            for date in ["2020-01-02", "2020-01-03"]:
                for index, model in enumerate(model_labels()):
                    records.append(dict(forecast_date=date, model=model,
                        **{metric: float(index) for metric in LOSS_COLUMNS}))
            write_loss_reports(pd.DataFrame(records), Path(folder), bootstrap_replications=5)
            means = pd.read_csv(Path(folder) / "mean_losses.csv")
            self.assertEqual(list(means.model), list(model_labels()))
            self.assertEqual(means[LOSS_COLUMNS[0]].tolist(), list(range(6)))
            mcs = pd.read_csv(Path(folder) / "mcs_results.csv")
            self.assertEqual(len(mcs), len(LOSS_COLUMNS) * 6)
            self.assertTrue(mcs.status.eq("deferred_insufficient_observations").all())


if __name__ == "__main__":
    unittest.main()
