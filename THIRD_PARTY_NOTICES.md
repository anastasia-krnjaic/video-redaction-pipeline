# Third-party notices

These notices identify dependencies and components referenced by the source, tests, images and reproduction tools. They grant no license to the author's project and do not authorize publication. The package contains source, configuration and rendered illustrations. Install dependencies separately. It contains no installed environments, compiled frontend bundle, browser, codec binary, font file, model weights or training data.

Versions below follow the [tested Python constraints](requirements-tested.txt), [project configuration](pyproject.toml), [frontend manifest](frontend/package.json) and [lockfile](frontend/package-lock.json). License identifiers reflect package metadata and upstream notices. For exact terms, use the license and third-party notice files in the particular distribution you install. If you redistribute generated bundles or binaries, review their complete dependency contents and accompanying notices separately.

## Python

| Component | Tested version | License information |
|---|---|---|
| [Click](https://raw.githubusercontent.com/pallets/click/main/LICENSE.txt) | 8.5.1 | BSD-3-Clause |
| [NumPy](https://raw.githubusercontent.com/numpy/numpy/main/LICENSE.txt) | 2.5.5 | Core BSD-3-Clause. The installed wheel declares `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` and includes component notices. |
| [opencv-python](https://raw.githubusercontent.com/opencv/opencv-python/master/README.md) | 4.14.0.94 | The wheel metadata identifies Apache 2.0. The [OpenCV library](https://raw.githubusercontent.com/opencv/opencv/4.14.0/LICENSE) uses Apache-2.0. The [packaging scripts](https://raw.githubusercontent.com/opencv/opencv-python/master/LICENSE.txt) use MIT, © Olli-Pekka Heinisuo. |
| [Playwright for Python](https://raw.githubusercontent.com/microsoft/playwright-python/main/LICENSE) | 1.66.0 | Apache-2.0 |
| [greenlet](https://raw.githubusercontent.com/python-greenlet/greenlet/master/LICENSE) | 3.5.6 | MIT AND PSF-2.0, including Stackless-derived platform files |
| [pytest](https://raw.githubusercontent.com/pytest-dev/pytest/8.4.2/LICENSE) | 8.4.2 | MIT |
| [iniconfig](https://raw.githubusercontent.com/pytest-dev/iniconfig/main/LICENSE) | 2.3.1 | MIT |
| [packaging](https://raw.githubusercontent.com/pypa/packaging/main/LICENSE) | 26.4 | Apache-2.0 OR BSD-2-Clause |
| [pluggy](https://raw.githubusercontent.com/pytest-dev/pluggy/main/LICENSE) | 1.7.0 | MIT |
| [Pygments](https://raw.githubusercontent.com/pygments/pygments/master/LICENSE) | 2.21.0 | BSD-2-Clause |
| [Ruff](https://raw.githubusercontent.com/astral-sh/ruff/main/LICENSE) | 0.17.7 | MIT with additional component notices in the installed license |

The tested OpenCV wheel includes separate `cv2/LICENSE.txt` and `cv2/LICENSE-3RD-PARTY.txt` files. The latter includes LGPL 2.1 text for the wheel's FFmpeg libraries and other components. The command-line FFmpeg installation described below is separate.

[Python 3.12](https://docs.python.org/3.12/license.html) uses PSF License Version 2 with additional notices. [pip 24.0](https://raw.githubusercontent.com/pypa/pip/24.0/LICENSE.txt) and the [setuptools build backend](https://raw.githubusercontent.com/pypa/setuptools/main/LICENSE) use MIT. The build configuration requires setuptools 69 or later.

## React application and icons

The production dependency entries in the lockfile are listed below. The application uses Lucide icons in the player and session controls visible in the UI illustrations.

| Package | Locked version | Attribution |
|---|---|---|
| [React, React DOM](https://raw.githubusercontent.com/facebook/react/v18.3.1/LICENSE) and scheduler | 18.3.1, 18.3.1 and 0.23.2 | MIT, Facebook, Inc. and its affiliates |
| [loose-envify](https://raw.githubusercontent.com/zertosh/loose-envify/v1.4.0/LICENSE) | 1.4.0 | MIT, © 2015 Andres Suarez |
| [js-tokens](https://raw.githubusercontent.com/lydell/js-tokens/v4.0.0/LICENSE) | 4.0.0 | MIT, © 2014–2018 Simon Lydell |
| [lucide-react](https://raw.githubusercontent.com/lucide-icons/lucide/0.468.0/LICENSE) | 0.468.0 | ISC, with [Feather](https://raw.githubusercontent.com/feathericons/feather/v4.29.1/LICENSE) portions under MIT. The notice below preserves the dates in the locked Lucide release. |

### Lucide notice from the installed release

```text
ISC License

Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

### MIT terms for React, React DOM, scheduler and Feather portions

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.
Copyright (c) 2013-2022 Cole Bemis (Feather portions credited by Lucide).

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

## Frontend development and testing

| Package | Locked version | License and credits |
|---|---|---|
| [@playwright/test](https://raw.githubusercontent.com/microsoft/playwright/v1.49.1/LICENSE) | 1.49.1 | Apache-2.0, Microsoft Corporation. Its [NOTICE](https://raw.githubusercontent.com/microsoft/playwright/v1.49.1/NOTICE) credits Apache-2.0 code derived from Puppeteer. |
| [@types/node, @types/react, @types/react-dom](https://raw.githubusercontent.com/DefinitelyTyped/DefinitelyTyped/master/LICENSE) | 22.10.2, 18.3.12, 18.3.1 | MIT, Microsoft Corporation and definition contributors |
| [@vitejs/plugin-react](https://raw.githubusercontent.com/vitejs/vite-plugin-react/plugin-react@4.3.4/LICENSE) | 4.3.4 | MIT, Yuxi (Evan) You and Vite contributors |
| [ESLint](https://raw.githubusercontent.com/eslint/eslint/v9.17.0/LICENSE) | 9.17.0 | MIT, OpenJS Foundation and other contributors |
| [TypeScript](https://raw.githubusercontent.com/microsoft/TypeScript/v5.7.2/LICENSE.txt) | 5.7.2 | Apache-2.0, Microsoft. See also the installed `ThirdPartyNoticeText.txt`. |
| [typescript-eslint](https://raw.githubusercontent.com/typescript-eslint/typescript-eslint/v8.18.1/LICENSE) | 8.18.1 | MIT, typescript-eslint and other contributors |
| [Vite](https://raw.githubusercontent.com/vitejs/vite/v6.0.5/LICENSE) | 6.0.5 | MIT, VoidZero Inc. and Vite contributors |
| [Vitest](https://raw.githubusercontent.com/vitest-dev/vitest/v2.1.8/LICENSE) | 2.1.8 | MIT, Vitest Team |

Vite and Vitest provide additional bundled dependency notices in their installed license files. The table lists direct tools. Transitive development dependencies have their own terms. [Node.js 26.0.0](https://raw.githubusercontent.com/nodejs/node/v26.0.0/LICENSE) includes MIT and third-party terms. [npm 11.16.0](https://raw.githubusercontent.com/npm/cli/v11.16.0/LICENSE) declares Artistic-2.0. Browser use is subject to the applicable [Chrome terms](https://www.google.com/chrome/terms/) or [Firefox notices](https://www.mozilla.org/en-US/about/legal/terms/firefox/).

## External encoding and illustration tools

- The application invokes FFmpeg and FFprobe as external programs. [FFmpeg licensing](https://ffmpeg.org/legal.html) depends on build configuration. Both tested Homebrew 9.0.1 programs report GPL-3.0-or-later via `-L`. The tested [Homebrew x264](https://formulae.brew.sh/formula/x264) formula identifies GPL-2.0-or-later. No codec binaries are supplied.
- The [presentation scripts](docs/media.md) used [Pillow 11.1.0](https://raw.githubusercontent.com/python-pillow/Pillow/11.1.0/LICENSE) under MIT-CMU. Credits include Secret Labs AB, Fredrik Lundh and contributors, and Jeffrey A. Clark and contributors. Avenir Next and Menlo were supplied by the system. Consult the applicable [Apple software terms](https://www.apple.com/legal/sla/) and font permissions for your use.

## Optional pretrained model integrations

The synthetic demo and study inject observations. They require no pretrained inference. The optional inference extra references [OpenVINO 2026.2.1](https://pypi.org/project/openvino/2026.2.1/) under [Apache-2.0](https://raw.githubusercontent.com/openvinotoolkit/openvino/master/LICENSE).

- **Face detector.** Intel Corporation's [Open Model Zoo manifest for face-detection-adas-0001](https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/master/models/intel/face-detection-adas-0001/model.yml) points to the [Apache-2.0 license](https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/master/LICENSE). The adapter expects separately provided XML and BIN files.
- **Plate detector.** The [Open Image Models registry](https://raw.githubusercontent.com/ankandrew/open-image-models/f22000e02b30642f317cdba7755c0631638b109e/open_image_models/detection/core/hub.py) identifies the YOLOv9-S-608 ONNX export. The [repository software](https://raw.githubusercontent.com/ankandrew/open-image-models/f22000e02b30642f317cdba7755c0631638b109e/LICENSE) at that revision carries the MIT license, © 2024 ankandrew. Its [maintainer's clarification](https://github.com/ankandrew/open-image-models/issues/20) leaves open how [upstream YOLOv9 GPL-3.0 terms](https://github.com/WongKinYiu/yolov9/blob/main/LICENSE.md) apply to exported weights. Redistribution rights for the specific checkpoint and training data remain unconfirmed.

No model artifact or dataset was inspected for this packaging check. Verify provenance and terms for the specific files before any separate redistribution.
