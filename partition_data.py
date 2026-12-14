import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader

NUM_CLIENTS = 5

torch.manual_seed(42)

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
  root='./data',
  train=True,
  download=True,
  transform=transform
)

# Generate random indices
indices = torch.randperm(len(train_dataset))

# Divide indices among clients
client_indices = torch.tensor_split(
  indices,
  NUM_CLIENTS
)

client_datasets = []

for client_id, indices in enumerate(client_indices):
  
  client_dataset = Subset(
    train_dataset,
    indices.tolist()
  )
  
  client_datasets.append(client_dataset)
  
  print(
    f"Client {client_id + 1}: "
    f"{len(client_dataset)} training samples"
  )
  
total_samples = sum(
  len(dataset) for dataset in client_datasets
)

print("Total Samples distributed: ", total_samples)

all_indices = torch.cat(client_indices)
sorted_indices = torch.sort(all_indices).values
original_indices = torch.arange(len(train_dataset))

if torch.equal(sorted_indices, original_indices):
  print("Verification Successful!")
  print("No samples are missing or duplicated")
  
else:
  print("Verification failed!")
  
BATCH_SIZE = 32

client_train_loaders = []

for client_dataset in client_datasets:
  
  train_loader = DataLoader(
    client_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
  )
  
  client_train_loaders.append(train_loader)
  
first_client_loader = client_train_loaders[0]

print("\nNumber of batches for Client 1: ", len(first_client_loader))
images, labels = next(iter(first_client_loader))

print("Batch image shape: ", images.shape)
print("Batch labels shape: ", labels.shape)

  
