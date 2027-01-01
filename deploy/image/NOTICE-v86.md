# Additional changes in the S1 v86 release

The opt-in `/opt/rad1/serve-history` program and the matching direct probe use
Radiance from <https://git.stilldeadco.de/radiance/radiance-ro> at revision
`9de96b5faed138c869a36611e8f269d229454c4c`.
Copyright 2026 Deadcode and the radiance contributors. See LICENSE, NOTICE and
IMPORT.md in this directory for the Apache-2.0 terms and earlier modifications.

The S1 fork applies change 0628 on top of its existing token-ID prompt support
to the opt-in programs. The patch `tools/rad1-direct/chat-history.patch` changes
the server, chat-history boundaries and tokenizer under `core/server` and
`core/text`. It reuses proven token boundaries and checks the offset range
before processing a rendered request. The ordinary serve and direct programs
retain the v85 binaries. The separate GGML tests use the shared RAD1 catalog
from 0629 and add selected Mistral experts (0631) and routing (0632).

Unicode-derived data in the text processing code is covered by the accompanying
LICENSE.unicode. See LICENSE.ggml and the other bundled notices for their
respective components. Model weights are provided separately.
