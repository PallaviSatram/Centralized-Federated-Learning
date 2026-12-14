import torch
from model import MNISTModel

model = MNISTModel()

sample_images = torch.randn(32, 1, 28, 28)

outputs = model(sample_images)

print("Output shape: ", outputs.shape)

print(model)