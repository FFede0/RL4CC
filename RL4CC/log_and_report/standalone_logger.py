"""Use Tune's result callbacks for standalone algorithms on Ray without trial loggers."""

from pathlib import Path
from ray.rllib.utils.from_config import from_config
from ray.tune.logger import CSVLoggerCallback, JsonLoggerCallback, TBXLoggerCallback


class _LocalTrial:
  """Local output information used by Tune's file logger callbacks."""
  checkpoint = None
  evaluated_params = None

  def __init__(self, config, logdir):
    self.config = config
    self.local_path = logdir

  def init_local_path(self):
    Path(self.local_path).mkdir(parents=True, exist_ok=True)


class _CallbackLogger:
  def __init__(self, trial, callbacks):
    self.trial = trial
    self.callbacks = callbacks

  def on_result(self, result):
    for callback in self.callbacks:
      callback.log_trial_result(result["training_iteration"], self.trial, result)

  def close(self):
    for callback in self.callbacks:
      callback.log_trial_end(self.trial)


def make_result_logger(config, logdir):
  options = dict(config.get("logger_config") or {})
  kind = options.pop("type", "ray.tune.logger.UnifiedLogger")
  options.pop("logdir", None)
  name = None
  if isinstance(kind, str) and kind.startswith("ray.tune.logger."):
    name = kind.rsplit(".", 1)[-1]
  builtins = {"CSVLogger": CSVLoggerCallback, "JsonLogger": JsonLoggerCallback,
              "TBXLogger": TBXLoggerCallback}
  if name == "UnifiedLogger":
    callbacks = [JsonLoggerCallback(), CSVLoggerCallback()]
    try:
      callbacks.append(TBXLoggerCallback())
    except ImportError:
      pass  # TensorBoardX is optional for Ray's default logger.
  elif name == "NoopLogger":
    callbacks = []
  elif name in builtins:
    callbacks = [builtins[name]()]
  else:
    # Preserve user-defined logger classes with the (config, logdir) interface.
    return from_config(cls=kind, _args=[options], logdir=logdir)
  return _CallbackLogger(_LocalTrial(config.to_dict(), logdir), callbacks)
