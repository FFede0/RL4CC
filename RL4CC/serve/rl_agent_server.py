"""
Copyright 2026 Federica Filippini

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
from RL4CC.utilities.common import load_config_file, NumpyEncoder
from RL4CC.log_and_report.rl4cc_logger import Logger
from RL4CC.algorithms.algorithm import Algorithm

from ray.rllib.connectors.agent.obs_preproc import ObsPreprocessorConnector
from ray.rllib.utils.typing import AgentConnectorDataType
from gymnasium.spaces import Dict as gdict
from fastapi.responses import JSONResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import numpy as np
import datetime
import json
import os
import traceback

APP_BOOTSTRAP_MODULES = os.environ.get("APP_BOOTSTRAP_MODULES", "")
if APP_BOOTSTRAP_MODULES:
  for module in APP_BOOTSTRAP_MODULES.split(","):
    module = module.strip()
    if module:
      __import__(module)

APP_BOOTSTRAP_MODULES = os.environ.get("APP_BOOTSTRAP_MODULES", "")
if APP_BOOTSTRAP_MODULES:
  for module in APP_BOOTSTRAP_MODULES.split(","):
    module = module.strip()
    if module:
      __import__(module)


##############################################################################
# CONFIG
##############################################################################
class Settings:
  def __init__(self) -> None:
    self.LOG_FILE_BASE = os.getenv("LOG_FILE_BASE")  # optional
    self.CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR")
    self.CONFIGURATION_FILE = os.environ.get("CONFIGURATION_FILE")
    # check required fields
    required = {
      "CHECKPOINT_DIR": self.CHECKPOINT_DIR,
      "CONFIGURATION_FILE": self.CONFIGURATION_FILE
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
      raise RuntimeError(
        f"Missing required environment variables: {', '.join(missing)}"
      )
    # open configuration
    self.config = load_config_file(self.CONFIGURATION_FILE)

settings = Settings()


##############################################################################
# HELPER FUNCTIONS
##############################################################################
def build_logger(tag: str) -> Logger:
  if settings.LOG_FILE_BASE:
    log_file = f"{settings.LOG_FILE_BASE}_{tag}_{date_to_string()}.log"
    check_create_dirs(log_file, True)
    log_stream = open(log_file, "a")
    logger = Logger(
      name = "RLAgentServer", out_stream = log_stream, verbose = 2
    )
    return logger
  return Logger(name = "RLAgentServer", verbose = 4)


def check_create_dirs(file: str, create: bool = True) -> None:
  """
  Function to check if a file lies in an existing directory
  and, if desired, create the missing directories.

  Parameters
  ----------
  file: str
    The name of the file to be checked.

  create: bool (default = True)
    If True, the missing directories are created.
    If False, an error is raised.

  Raises
  ------
  NotADirectoryError
    The input file lies in a non existing directory.
  """
  # name of the directory
  directory = os.path.dirname(file)
  # check if it does not exist
  if (directory != "") and (not os.path.isdir(directory)):
    # create the directories
    if create: os.makedirs(directory)
    # else raise an error
    else:
      raise NotADirectoryError(
        f"The directory {directory}, where the file {file} should"
        " be created. does not exist."
      )


def close_logger(logger: Logger) -> None:
  if settings.LOG_FILE_BASE:
    logger.out_stream.close()


def date_to_string() -> str:
  """
  Function to convert the current date and time into a string
  with the format %Y-%m-%d_%H-%M-%S.%f
  """
  # get the current date
  x = datetime.datetime.now()
  # convert the datetime object to string of specific format
  datetimeStr = x.strftime("%Y-%m-%d_%H-%M-%S.%f")
  return datetimeStr

def preprocess(obs, policy):
  """Return the given observation preprocessed using the policy's preprocessing pipeline.

  The main use case of this function is to convert a dict observation space to a
  flatten 1D array. The output can be passed directly to the model.
  """
  # How the preprocessing is done here is the result of hours of reverse-engineering
  # Ray RLlib code...
  pp = policy.agent_connectors[ObsPreprocessorConnector]
  pp = pp[0]

  _input_dict = {"obs": obs}

  acd = AgentConnectorDataType("0", "0", _input_dict)
  pp.reset(env_id="0")
  ac_o = pp([acd])[0]
  obs_pp = ac_o.data["obs"]

  return obs_pp

def format_policy_observation(values: dict, policy):
  policy_space = policy.observation_space
  space = getattr(policy_space, "original_space", policy_space)
  if isinstance(space, (dict, gdict)):
    observation = {
      key: np.asarray(value, dtype=space[key].dtype).reshape(space[key].shape)
      for key, value in values.items()
    }
    if space is not policy_space:
      return preprocess(observation, policy)
    return observation
  value, = values.values()
  return np.asarray(value, dtype=space.dtype).reshape(space.shape)


def format_observation(unformatted_obs: dict):
  if not algo.is_multi_agent():
    return format_policy_observation(unformatted_obs, algo.get_policy())
  return {
    agent: format_policy_observation(unformatted_obs[agent], algo.get_policy(agent))
    for agent in algo.algo_config.policies if unformatted_obs.get(agent) is not None
  }


##############################################################################
# SCHEMA(s)
##############################################################################
class ActionRequest(BaseModel):
  observation: Dict[str, Any]
  agent_parameters: Dict[str, Any] = {}  # optional, defaults to empty dict


##############################################################################
# APP & ALGORITHM
##############################################################################
app = FastAPI()
algo = Algorithm(
  settings.config["algorithm"], checkpoint_path = settings.CHECKPOINT_DIR
)

##############################################################################
# ROUTES
##############################################################################
@app.get("/")
def is_alive():
  return {
    "message": "The agent is up & running!",
    "endpoints": ["/action"],
  }


@app.post("/action")
def post_action_request(body: ActionRequest):
  """
  Function getting a json with the current environment state and returning
  the next agent(s) action(s).
  """
  # create a logger
  logger = build_logger("action")
  try:
    # retrieve the content of the request
    logger.log("Reading request...", 0)
    unformatted_obs = body.observation
    agent_parameters = body.agent_parameters
    logger.log(
      f"  Request content --> {unformatted_obs}; {agent_parameters}", 2
    )
    logger.log("Request read.", 1)
    # extract the state and the agent parameters
    logger.log("Formatting observation...", 0)
    observation = format_observation(unformatted_obs)
    logger.log("Observation formatted.", 1)
    logger.log(f"  Formatted observation: {observation}", 2)
    # require action
    explore = agent_parameters.get("explore", False)
    logger.log(f"Interrogating the agent (explore={explore})...", 0)
    action = algo.compute_single_action(observation, explore)
    logger.log(f"Chosen action: {action}", 2)
    logger.log("Agent interrogated.", 1)
    dec_action = JSONResponse(
      content = json.loads(json.dumps(action, cls = NumpyEncoder))
    )
    return dec_action
  except Exception as e:
      logger.err(f"Exception: {e}")
      logger.err(traceback.format_exc())
      raise HTTPException(status_code = 500, detail = str(e))
  finally:
    close_logger(logger)


# @app.post("/train")
# def post_continue_training(body):
#   # create a logger
#   logger = build_logger("train")
#   try:
#     # retrieve the content of the design time file
#     logger.log("Receiving request...", 0)
#     experience_json = body.experience
#     logger.log(f"Request (i.e., experience) --> {experience_json}", 2)
#     logger.log("Request received.", 1)
#     # call the training procedure
#     train_agent(
#       experience = experience_json,
#       configuration_directory = os.path.dirname(settings.CONFIGURATION_FILE),
#       plot_directory = None,
#       logger = logger
#     )
#     return {"status": "Training completed."}
#   except Exception as e:
#     raise HTTPException(status_code=500, detail=str(e))
#   finally:
#     close_logger(logger)

