from dataset.loaders import build_dataloaders

loaders = build_dataloaders(MANO_DIR) # default: batch_size=8, train_stride=3               
num_epochs = 5
for step, batch in enumerate(loaders["test"]):  
    break