import torch

def train(model, train_loader, optimizer, loss_fn, device):
    model.train()
    total_train_loss = 0
    valid_batches = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch.x, batch.edge_index, batch.batch)

        if torch.isnan(pred).any():
            print("NaN detected in predictions; skipping this batch.")
            continue

        loss = loss_fn(pred, batch.y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_train_loss += loss.item()
        valid_batches += 1

    return total_train_loss / max(valid_batches, 1)


def validate(model, val_loader, loss_fn, device):
    model.eval()
    total_val_loss = 0
    valid_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch)

            if torch.isnan(pred).any():
                print("NaN detected in validation; skipping this batch.")
                continue

            loss = loss_fn(pred, batch.y.view(-1))
            total_val_loss += loss.item()
            valid_batches += 1

    return total_val_loss / max(valid_batches, 1) 
