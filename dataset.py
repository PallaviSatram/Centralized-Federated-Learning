import torch
from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
  root="./data",
  train=True,
  download=True,
  transform=transform
)

test_dataset = datasets.MNIST(
  root="./data",
  train=False,
  download=True,
  transform=transform
)

print("Training dataset size: ", len(train_dataset))
print("Testing dataset size: ", len(test_dataset))

image, label = train_dataset[0]

print("Image shape", image.shape)
print("Image label:", label)
print("Image data type: ", image.dtype)
print("Minimum pixel value: ", image.min().item())
print("Maximum pixel value: ", image.max().item())

