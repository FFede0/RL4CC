import pytest
import ray


@pytest.fixture(scope="session")
def ray_runtime():
  # RLlib discards the registered environments and models when Ray shuts down.
  ray.init(address="local", num_cpus=1, include_dashboard=False)
  try:
    yield
  finally:
    ray.shutdown()
