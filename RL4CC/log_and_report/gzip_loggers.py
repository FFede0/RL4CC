"""
Copyright 2025 Federica Filippini

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
from ray.tune.utils.util import SafeFallbackEncoder
from ray.tune.utils import flatten_dict
from ray.tune import logger as tune_logger

from pathlib import Path
import gzip
import json
import csv


# Older Ray versions expose these base classes to custom logger consumers.
Logger = getattr(tune_logger, "Logger", object)
CSVLogger = getattr(tune_logger, "CSVLogger", object)


class JsonGzipLogger(Logger):
  """Append training results to a gzip-compressed JSON Lines file."""

  def __init__(self, config, logdir, trial=None):
    self.config = config
    self.logdir = logdir
    self.trial = trial
    self.file = gzip.open(Path(logdir) / "result.json.gz", "at", encoding="utf-8")

  def on_result(self, result):
    json.dump(result, self.file, cls=SafeFallbackEncoder)
    self.file.write("\n")
    self.flush()

  def update_config(self, config):
    pass

  def close(self):
    self.file.close()

  def flush(self):
    self.file.flush()


class CsvGzipLogger(CSVLogger):
  """Append training and evaluation results to separate compressed CSV files."""

  def __init__(self, config, logdir, trial=None):
    self.config = config
    self.logdir = logdir
    self.trial = trial
    self.outputs = {}

  def _write_row(self, filename, metrics):
    row = flatten_dict(metrics, delimiter="/")
    if filename not in self.outputs:
      path = Path(self.logdir) / filename
      fields = None
      if path.exists():
        with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
          fields = next(csv.reader(stream), None)
      stream = gzip.open(path, "at", newline="", encoding="utf-8")
      writer = csv.DictWriter(stream, fields or row.keys(), extrasaction="ignore")
      self.outputs[filename] = stream, writer
      if fields is None:
        writer.writeheader()
    stream, writer = self.outputs[filename]
    writer.writerow(row)
    stream.flush()

  def on_result(self, result):
    metrics = result.copy()
    metrics.pop("config", None)
    self._write_row("progress.csv.gz", metrics)
    if "evaluation" in metrics:
      self._write_row("evaluations.csv.gz", {
        **metrics["evaluation"], "after_training_iteration": metrics["training_iteration"]
      })

  def update_config(self, config):
    pass

  def flush(self):
    for stream, _ in self.outputs.values():
      stream.flush()

  def close(self):
    for stream, _ in self.outputs.values():
      stream.close()
    self.outputs.clear()
