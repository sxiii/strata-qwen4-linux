# Third-Party Notices — MIT Components Ported for Patch 0009

## llamAmpere (`speculative-copy-json.h`, `speculative-lookconf.h`)
- **Upstream Repository:** https://github.com/JakeATX/llamAmpere (derived from llama.cpp)
- **Reference Release / Commit:** `v0.8.1`, commit `56cec26e`
- **License:** MIT License
- **Files Derived/Ported:**
  - `engine/include/strata/spec/json_copy_drafter.hpp` (token-ID JSON-escape copy-speculation matcher & adaptive lookup confidence controller `LookConf`)

```text
MIT License

Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2026 llamAmpere contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
