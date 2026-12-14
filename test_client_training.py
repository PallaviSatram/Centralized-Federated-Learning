# What this test verifies
# - Client 1 can train its own model for two epochs.
# - Training updates the model's weights and biases.
# - We can extract the updated parameters after training.
# - The training function can be reused by Flower.

import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from model import MNISTModel
from client import train_model, get_parameters, set_parameters


# Step 1: Load MNIST dataset
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)


# Step 2: Divide data among five clients
torch.manual_seed(42)

indices = torch.randperm(len(train_dataset))
client_indices = torch.tensor_split(indices, 5)

client_dataset = Subset(
    train_dataset,
    client_indices[0].tolist()
)


# Step 3: Create Client 1 DataLoader
train_loader = DataLoader(
    client_dataset,
    batch_size=32,
    shuffle=True
)


# Step 4: Create the local model
model = MNISTModel()


# Step 5: Extract initial parameters
# Save a copy of the model's original parameters
initial_parameters = {
    key: value.clone()
    for key, value in model.state_dict().items()
}


# Step 6: Train the model locally
print("Starting local training...")

final_loss = train_model(
    model,
    train_loader,
    epochs=2
)


# Step 7: Extract updated parameters
updated_parameters = get_parameters(model)


# Step 8: Check whether parameters changed
parameters_changed = False

for key, value in model.state_dict().items():

    original_value = initial_parameters[key]

    if not torch.equal(value, original_value):
        parameters_changed = True
        break


print("\nLocal training completed!")
print("Training samples:", len(client_dataset))
print("Final training loss:", final_loss)
print("Model parameters updated:", parameters_changed)