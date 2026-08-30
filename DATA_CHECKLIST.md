# DATA CHECKLIST — drop the following into `data/`

| Dataset | Expected path after you extract | Verify |
|---|---|---|
| APTOS 2019 | `data/aptos/train_images/*.jpg` (3,662 files) and `data/aptos/train.csv` | `ls data/aptos/train_images \| wc -l` == 3662; `head data/aptos/train.csv` has image + level 0–4 |
| Messidor-2 | `data/messidor2/images/*.jpg` and `data/messidor2/messidor_data.csv` | `head data/messidor2/messidor_data.csv` has an `eye`/`image` column and a `lesionStatus` (0/1 non-ref, 2 referable) column |
| IDRiD | `data/idrid/A. Segmentation/original_imgs/*` (81) and `data/idrid/A. Segmentation/ground_truth/*` (81) | `ls data/idrid/A. Segmentation` shows both subdirs |

Once all three are in place run:
```bash
source .venv/bin/activate
python run_pipeline.py data
```
It will assert file counts, auto-detect the APTOS/Messidor CSVs and image
columns, build the 70/15/15 split, and print class distributions before
stopping.

If the APTOS CSV uses a non-standard name, place it at `data/aptos/*.csv`
and it will be picked up automatically. If the column names differ, edit
`src/data_split.py::find_csv` to add your column (one-line change).
