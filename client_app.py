from flwr.clientapp import ClientApp
from flwr.app import Message, Context, MetricRecord, RecordDict

from model import MNISTModel
from client import set_parameters, get_parameters, train_model
from partition_data import client_train_loaders

app = ClientApp()

@app.train()
def train(msg : Message, context : Context):
  
  model = MNISTModel()
  
  server_parameters = msg.content["arrays"]
  set_parameters(model, server_parameters)
  
  # Get this client's partition ID
  partition_id = context.node_config["partition-id"]

  # Check that the partition ID is valid
  if partition_id < 0 or partition_id >= len(client_train_loaders):
      raise ValueError(f"Invalid partition ID: {partition_id}")

  # Select this client's own training data
  train_loader = client_train_loaders[partition_id]

  print(f"Client {partition_id + 1} is training on {len(train_loader.dataset)} samples")
  
  train_loss = train_model(
    model,
    train_loader,
    epochs=2
  )
  
  updated_parameters = get_parameters(model)
  
  metrics = MetricRecord({
    "train_loss" : float(train_loss),
    "num-examples" : len(train_loader.dataset)
  })
  
  content = RecordDict({
    "arrays" : updated_parameters,
    "metrics" : metrics
  })
  
  return Message(
    content=content,
    reply_to=msg
  )
  