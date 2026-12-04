# Data provenance and attribution

The observations are derived from [Dingdong-Inc/FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT), developed by Dingdong-Inc and released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

The source revision used by this project is:

`dcf724623c45d4b0029521297618eff1a95668ec`

| Source file | SHA-256 |
|---|---|
| `data/train.parquet` | `e744c537ed16a8254c50f8456de7c5614866d4d8b6787e3cc3b67be02ea2f1e3` |
| `data/eval.parquet` | `370ca7f995d2a059744e1659eb681e60db694bec2f80a84252426afdd2b6d626` |

## Derived files

- `data/basket.csv` identifies 240 selected store–product pairs in city 0 and first-level category 15. The roster records a historical screening mean for each pair.
- `data/daily_total.csv` contains 463 daily aggregate observations across the fixed roster, from 14 April 2024 to 20 July 2025.
- `data/data_profile.json` records the source version, hashes, sample scope and preparation assumptions.
- Result tables and figures contain model outputs and summaries based on this derived dataset.

Daily sales are summed. Promotion and activity flags are converted to coverage fractions, discount depth is averaged, and weather and stockout measurements are averaged over the fixed pairs. Simultaneous zero temperature, humidity and wind values are flagged during preparation. The selected historical rows contain no such weather flags. Original measurements use the source's normalized scale.

The fixed roster was screened using 14 April 2024–13 April 2025. It requires daily coverage, positive average sales, at most 20% zero-sale dates, at least 20 promoted and non-promoted dates, at least 20 stockout and non-stockout dates, and five distinct discount values. Official evaluation identities restrict eligibility. Evaluation sales were not used for roster selection.

These files are adapted data, and this document supplies the source attribution, version and description of changes. CC BY 4.0 applies to the dataset and adapted data. It does not imply endorsement by Dingdong-Inc or determine the licensing of unrelated software.
