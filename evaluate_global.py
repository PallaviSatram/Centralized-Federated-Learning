import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MNISTModel

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
  root="./data",
  train=False,
  download=True,
  transform=transform
)

test_loader = DataLoader(
  test_dataset,
  batch_size=32,
  shuffle=False
)

model = MNISTModel()

state_dict = torch.load(
  "global_model.pt",
  map_location="cpu",
  weights_only=True
)

model.load_state_dict(state_dict)

model.eval()

criterion = nn.CrossEntropyLoss()

total_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
  for images, labels in test_loader:
    outputs = model(images)
    
    loss = criterion(outputs, labels)
    total_loss += loss.item() * labels.size(0)
    
    predictions = torch.argmax(outputs, dim=1)
    
    correct += (predictions == labels).sum().item()
    total += labels.size(0)
    
average_loss = total_loss / total
accuracy = (correct / total) * 100

print("\nGlobal Model Evaluation")
print("-----------------------")
print("Total test samples:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Test Loss: {average_loss:.4f}")
print(f"Test Accuracy: {accuracy:.2f}%")
