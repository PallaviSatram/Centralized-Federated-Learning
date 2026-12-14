import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import MNISTModel

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
  root = "./data",
  train=True,
  download=True,
  transform=transform
)

torch.manual_seed(42)
indices = torch.randperm(len(train_dataset))
client_indices = torch.tensor_split(indices, 5)

client_dataset = Subset(
  train_dataset,
  client_indices[0].tolist()
)

train_loader = DataLoader(
  client_dataset,
  batch_size=32,
  shuffle=True
)

model = MNISTModel()

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
  model.parameters(),
  lr=0.01
)

model.train()

total_loss = 0

for images, labels in train_loader:
  
  optimizer.zero_grad()
  
  outputs = model(images)
  
  loss = criterion(outputs, labels)
  
  loss.backward()
  
  optimizer.step()
  
  total_loss += loss.item()
  
average_loss = total_loss / len(train_loader)

print("Training completed!")
print("Number of training samples:", len(client_dataset))
print("Number of batches:", len(train_loader))
print("Average training loss:", average_loss)

  