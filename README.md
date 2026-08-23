# Project Overview

This project focuses on predicting horse racing outcomes by scraping data from the Hong Kong Jockey Club (HKJC) website. Utilizing Selenium and BeautifulSoup4 for web scraping, and TensorFlow for implementing a deep neural network (DNN), this project aims to leverage machine learning to forecast race results.
Technologies Used

1. Selenium: Automates web browser interaction to retrieve racing data.
2. BeautifulSoup4: Parses HTML and XML documents, extracting relevant information.
3. TensorFlow: An open-source library used to develop and train ML models.

## Maintained pipeline

Install the maintained runtime with `python -m pip install -r requirements.txt`, or
the pinned quality environment with `python -m pip install -r requirements-ci.txt`.
Collection is explicit and bounded:

```bash
python geturl.py --start-date 2024-01-02 --days 1 --venue ST
```

Build a deterministic dataset only after collection reports completion:

```bash
python main.py --race-folder race2 --data-folder data3 --output 12_3_F.npy
```

Each successful `.npy` has an adjacent provenance JSON file. Collection and transform
commands also write status JSON. See `docs/data-schema.md` before offline migration.

The original TensorFlow experiments remain reproducible through
`requirements-legacy.txt`, but they are not maintained release inputs or excluded
maintained source. The release model boundary is `model_workflow.py`.
