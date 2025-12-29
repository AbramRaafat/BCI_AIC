# Brain Computer Interface

This repository is organized for a Brain-Computer Interface DL pipeline project. Below is a breakdown of the folder structure, their purposes, and a guide on how to use the project.

## Project Structure

```
.
├── configs/             # Configuration files for experiments
├── dataloader/          # Data loading and preprocessing scripts
├── evaluation/          # Metrics and evaluation logic
├── executor/            # Training and inference runners
├── model/               # Model architectures
├── notebooks/           # Jupyter notebooks for exploration/analysis
├── results/             # Output folder for experiment results
│   ├── checkpoints/     # Saved model weights
│   ├── predictions/     # Output predictions from the model
│   └── submissions/     # Submission files for competitions
├── utils/               # Utility functions and helper scripts
└── main.py              # Main script to run training/inference
```

### Detailed Directory Explanation

**1. configs/**
Contains YAML configuration files for experiments including:

- Model hyperparameters

- Dataset paths

- Training settings

- Evaluation parameters

**2. dataloader/**
Includes scripts for:

- Reading raw datasets

- Preprocessing

- Dataset splitting

- Creating PyTorch/TensorFlow Dataset classes

**3. evaluation/**
Implements:

- Accuracy, precision, recall, F1 score

- Confusion matrices

**4. executor/**
Contains training and inference logic:

- Training loops

- Evaluation pipelines

- Logging & checkpointing logic

**5. model/**
Defines neural network models.

**6. notebooks/** Notebooks utilizing the scripts.

**7. results/**
Stores outputs from experiments:

- **checkpoints/**: Saved model states (.pt)

- **predictions/**: Raw or processed prediction outputs

- **submissions/**: Previous submission files.

**8. utils/**
Contains general-purpose helper functions:

- Logging

- File handling

- Seed setup

- Plotting

**9. main.py**
Main script for running the project. You can typically train or test your model by running:

## How To Use

- Initialize a virtual environment

```
python3 -m venv bci
```

- Activate the virtual environment

```
source venv/bin/activate
```

- Install requirements

```
pip install -r requirements.txt
```

- Run main script for test & prediction
### MI
```
python main.py --task MI
```

### SSVEP
```
python main.py --data_path "BCI/dataset/data/" --results_dir "results/" --exp_name "ssvep_kaggle_run" --epochs 75 --batch_size 128 --aug_multiplier 5
```