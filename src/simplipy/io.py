"""Reading of SimpliPy YAML configuration files.

Provides :func:`load_config`, which loads a configuration from a dictionary or YAML
file.

Path resolution is deliberately NOT this module's job: which values are paths is
SCHEMA knowledge, so each path-valued key is resolved by its consumer, key-aware
(the rule-file keys against the config directory in ``SimpliPyEngine.from_config``;
``snapshot_at`` against the output directory and ``proposals`` against the config
directory in the ``find-rules`` CLI), never by the spelling of a value.
"""
import os
from typing import Any

import yaml

__all__ = ['load_config']


def load_config(config: dict[str, Any] | str) -> dict[str, Any]:
    '''
    Load a configuration file.

    Parameters
    ----------
    config : dict or str
        The configuration dictionary or path to the configuration file.

    Returns
    -------
    dict
        The configuration dictionary (a dictionary passed in is returned as it is).
        Path-valued entries are returned VERBATIM; resolution is the consumer's job (see
        the module docstring).

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the path exists but is not a file.
    '''

    if isinstance(config, str):
        config_path = config

        if not os.path.exists(config_path):
            raise FileNotFoundError(f'Config file {config_path} not found.')
        if os.path.isfile(config_path):
            with open(config_path, 'r') as config_file:
                config_ = yaml.safe_load(config_file)
        else:
            raise ValueError(f'Config file {config_path} is not a valid file.')
    else:
        config_ = config

    return config_
