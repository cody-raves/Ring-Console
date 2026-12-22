# <img src="ring-console/static/rings.svg" width="32" alt=""> Ring Console

[**Open Ring Console**](https://cody-raves.github.io/Ring-Console/) · [E-District findings](docs/e-district.md) · [Run locally or rebuild Pages](ring-console/README.md)

Estimate the next Apex Legends ring from a full-map screenshot. The GitHub Pages app processes the image in your browser. It doesn't upload your screenshot or keep a match history.

1. Choose the map and the two visible rings. Paste, drop or select a full, unzoomed screenshot.
2. Select **Predict** once. The app automatically crops the map, detects both rings, then predicts. It stops if it cannot detect the pair.
3. Check that the detected outlines follow both visible rings. The new circles are estimates. Each additional step uses the previous guess, so errors can accumulate.

## What's new

- **World's Edge and Storm Point:** turn on **Trial next-ring weights** to compare an experimental single-step estimate with the default. For example, use R2 + R3 to estimate R4. Leave it off for the standard forecast through R5.
- **Five map layers:** World's Edge, Storm Point, Broken Moon, Kings Canyon and Olympus use invalid ending circles from [Apex Legends Status](https://apexlegendsstatus.com/interactive-map). **Show invalid zones** toggles visibility only.
- **E-District:** select **No invalid-zone mask** for a geometry-only estimate. We verified ring sizes and timing, but not an exclusion map. [See what the data mining actually showed](docs/e-district.md).

The trial was tuned on past games. We need predictions recorded before the reveal in fresh matches to know whether it improves on the default. There is no verified live accuracy rate yet.

Source lives in [ring-console/](ring-console/). The separate [gh-pages branch](https://github.com/cody-raves/Ring-Console/tree/gh-pages) contains only the static site and browser runtime.
