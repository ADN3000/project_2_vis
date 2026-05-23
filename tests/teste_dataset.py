# tests/teste_dataset.py

from src.gtsrb import GTSRBDataset


dataset = GTSRBDataset(
    csv_file="data/Test.csv",
    root_dir="data/"
)

print(len(dataset))