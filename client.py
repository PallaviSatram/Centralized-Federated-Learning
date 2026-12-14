import torch
from model import MNISTModel
from flwr.app import ArrayRecord
import torch.nn as nn
import torch.optim as optim

# Step 1: Extract model parameters
def get_parameters(model):
  parameters = ArrayRecord(model.state_dict())
  return parameters

# Step 2: Load parameters into a model
def set_parameters(model, parameters):
  state_dict = parameters.to_torch_state_dict()
  model.load_state_dict(state_dict)
  

# Step 3: Train the model locally
def train_model(model, train_loader, epochs):

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Define optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01
    )

    # Train for the specified number of epochs
    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for images, labels in train_loader:

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update model weights
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {average_loss:.4f}"
        )

    return average_loss
