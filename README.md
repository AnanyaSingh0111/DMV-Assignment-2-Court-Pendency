# DMV Assignment 2 – Pendency of Court Cases of Crime against Women and Children

**Course:** Data Mining and Visualization (Experiments for Data Analytics and Visualization), IIIT Sonepat
**Student:** Madhav Arora, Roll No. 12413007, B.Tech Data Science and Analytics (2024–2028)
**Submitted to:** Dr. Mukesh Mann

## What this repository does

It looks at why so many court cases of crime against women and children stay pending in India:
how pendency changed from 2017 to 2024, which states and zones carry the backlog, how it relates
to police charge-sheeting and conviction, and how far Fast Track Special Courts (FTSCs) reach.
The full analytics lifecycle from the course is applied.

## Data (all real)

| File | Source |
|---|---|
| `data/court_disposal_panel.csv` | NCRB *Crime in India* 2017–2024, Vol. 1, Tables 3A.6 and 3A.8 (police and court disposal of crimes against women, state/UT-wise) |
| `data/ftsc_status.json` | Department of Justice answers in Parliament on FTSCs and exclusive POCSO courts, state-wise (2023–2026) |
| `data/njdg_snapshot.csv` | National Judicial Data Grid, pending cases in district courts, state-wise snapshot |

All three were compiled, with page references and PDF checksums, by the
[Women on Record](https://github.com/Varnasr/WomenOnRecord) project (data under CC BY 4.0).
`src/get_data.py` downloads them from a fixed commit; copies are kept in `data/raw/`.

## How to run

```bash
pip install -r requirements.txt
python src/get_data.py       # downloads and reshapes the real data
python src/analysis.py       # runs everything and writes charts to outputs/
```

`np.random.seed(12413007)` is used for the random parts (train/test masks, k-means, sampling).
