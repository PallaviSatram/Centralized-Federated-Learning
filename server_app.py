import torch

from flwr.app import ArrayRecord, Context
from flwr.serverapp import ServerApp, Grid
from flwr.serverapp.strategy import FedAvg

from model import MNISTModel

app = ServerApp()

@app.main()
def main(grid: Grid, context : Context):
  
  global_model = MNISTModel()
  # Convert model parameters into ArrayRecord
  initial_arrays = ArrayRecord(global_model.state_dict())
  
  strategy = FedAvg(
    fraction_train=1.0,
    fraction_evaluate=0.0,#donot request client-side evaluation
    min_train_nodes=5,
    min_available_nodes=5
  )
  
  result = strategy.start(
    grid=grid,
    initial_arrays=initial_arrays,
    num_rounds=5
  )
  
  final_state_dict = result.arrays.to_torch_state_dict()
  
  torch.save(
    final_state_dict,
    "global_model.pt"
  )
  
  print("\nFederated training completed!")
  print("Final global model saved successfully!")
  