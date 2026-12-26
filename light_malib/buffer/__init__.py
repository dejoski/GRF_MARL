# Copyright 2022 Digital Brain Laboratory, Yan Song and He jiang
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Keep local replay-table users independent of the distributed server imports.
__all__ = ["PolicyServer", "DataServer"]


def __getattr__(name):
    if name == "PolicyServer":
        from .policy_server import PolicyServer

        return PolicyServer
    if name == "DataServer":
        from .data_server import DataServer

        return DataServer
    raise AttributeError(name)
