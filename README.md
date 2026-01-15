# Action Recognition in Videos using CNN-LSTM

## Overview
This project uses deep learning to recognize human actions in video sequences. It combines **CNNs** for spatial feature extraction and **LSTMs** for temporal sequence learning.

Applications:
- Surveillance
- Healthcare
- Interactive Media

## Folder Structure
```
Action-Recognition-CNN-LSTM/
├── data/                # Video datasets
├── notebooks/           # EDA & preprocessing
├── src/                 # Model & training code
├── requirements.txt     # Python dependencies
└── README.md
```

## Installation
```bash
git clone <your_repo_url>
cd Action-Recognition-CNN-LSTM
pip install -r requirements.txt
```

## How to Run
1. Preprocess videos into frames (`notebooks/EDA_and_Preprocessing.ipynb`)
2. Train the model:
```bash
python src/train.py
```
3. Evaluate:
```bash
python src/evaluate.py
```

## License
This project is licensed under MIT License.
