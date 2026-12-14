# Centralized Federated Learning Using Flower and PyTorch

## Overview

This project implements a **Centralized Federated Learning (FL) system** using the Flower framework and PyTorch.

The system simulates five clients that collaboratively train a global machine learning model using the MNIST handwritten digit dataset. Each client trains the model locally using its own partition of the training data. The updated model parameters are sent to a central server, where the **Federated Averaging (FedAvg)** strategy aggregates them to update the global model.

The main objective is to demonstrate how multiple clients can collaboratively train a shared model without directly sharing their local training datasets.

## Architecture

The implementation follows a centralized client-server architecture:

1. **Central Server:** Initializes the global model and coordinates federated training rounds.
2. **Clients:** Five simulated clients independently train the received global model using their local MNIST data.
3. **Model Updates:** Each client sends its updated model parameters to the central server.
4. **FedAvg Aggregation:** The server aggregates client updates using Federated Averaging.
5. **Global Model:** The aggregated model is distributed to clients in the next round.
6. **Evaluation:** The final global model is evaluated using the MNIST test dataset.

## Technologies Used

- Python 3.13
- PyTorch
- Flower (FL framework)
- Ray (simulation backend)
- Torchvision
- MNIST Dataset

## Project Configuration

| Parameter | Configuration |
|---|---|
| Dataset | MNIST |
| Training samples | 60,000 |
| Testing samples | 10,000 |
| Number of clients | 5 |
| Data distribution | IID |
| Samples per client | 12,000 |
| Aggregation algorithm | FedAvg |
| Federated rounds | 5 |
| Local epochs | 2 |
| Batch size | 32 |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Loss function | Cross Entropy Loss |

## Model Architecture

A simple feedforward neural network (Multi-Layer Perceptron) is used for handwritten digit classification.

- Input layer: 784 features (28 × 28 image)
- Hidden layer: 128 neurons
- Activation function: ReLU
- Output layer: 10 neurons (digits 0–9)

## Project Structure

```text
Centralized-FL/
│
├── client.py
├── client_app.py
├── dataset.py
├── evaluate_global.py
├── global_model.pt
├── model.py
├── partition_data.py
├── requirements.txt
├── run_flower.py
├── server_app.py
├── test_client_training.py
├── test_model.py
├── train_local.py
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/PallaviSatram/Centralized-Federated-Learning.git
cd Centralized-Federated-Learning
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Step 1: Start federated training

```bash
python run_flower.py
```

This starts the Flower simulation with five clients using the Ray backend.

The server coordinates five federated learning rounds. In each round, clients perform local training and return their updated model parameters for aggregation.

After training, the final global model is saved as:

```text
global_model.pt
```

### Step 2: Evaluate the global model

```bash
python evaluate_global.py
```

This evaluates the trained global model on the MNIST test dataset and displays the test loss and classification accuracy.

**Note:** The MNIST dataset is downloaded automatically when required.

## Experimental Results

The model was evaluated after one and five federated learning rounds.

| Metric | 1 Round | 5 Rounds |
|---|---:|---:|
| Test Loss | 0.7115 | 0.3237 |
| Test Accuracy | 84.38% | 90.94% |

The five-round experiment achieved an accuracy improvement of **6.56 percentage points** over the one-round experiment.

These results demonstrate improved model performance through repeated local training and global aggregation.

## Important Implementation Notes

- Clients are simulated locally using Ray; they are not separate physical machines.
- The dataset is partitioned using an IID strategy.
- Client datasets remain local during the simulation; model parameters are exchanged with the server.
- Evaluation is performed separately on the server using the MNIST test dataset.
- The current implementation uses FedAvg as its aggregation strategy.

## Future Improvements

- Implement Non-IID data partitioning.
- Compare different federated aggregation strategies.
- Explore privacy-preserving mechanisms.
- Investigate security threats in federated learning.
- Evaluate performance with different numbers of clients.

## Author

**Pallavi Satram**

B.Tech – Computer Science and Engineering (Cyber Security)

Shri Vishnu Engineering College for Women

GitHub: [PallaviSatram](https://github.com/PallaviSatram)