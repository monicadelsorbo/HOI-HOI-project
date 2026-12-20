from dataset.loaders import build_dataloaders

MANO_DIR=""

loaders = build_dataloaders(MANO_DIR) # default: batch_size=8, train_stride=3               
num_epochs = 5
for epoch in range(num_epochs):
    for step, batch in enumerate(loaders["train"]):
      break