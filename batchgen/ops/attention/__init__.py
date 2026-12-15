# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""Attention modules for BatchGen.

Provides attention implementations for various model architectures:
- mla/: Multi-head Latent Attention (DeepSeek-style)
- gqa/: Grouped Query Attention (GPT-OSS-style)
- sink/: Attention sink tokens
"""

# Import submodules for easy access
from . import mla
from . import gqa
from . import sink

__all__ = [
    "mla",
    "gqa",
    "sink",
]
