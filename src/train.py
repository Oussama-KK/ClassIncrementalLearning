
def train_one_epoch (model, loader, criterion, optimiser, device):
  model.train()
  running_loss = 0
  correct = 0
  total = 0
  for images, labels in tqdm(loader, desc= "training"):
    images, labels = images.to(device), labels.to(device)

    optimiser.zero_grad()

    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimiser.step()

    running_loss += loss.item()
    _, predicted = torch.max(outputs, 1)
    total += labels.size(0)
    correct += (predicted == labels).sum().item()
  epoch_loss = running_loss / len(loader)
  epoch_acc  = correct / total
  return epoch_loss, epoch_acc




def train_task(model, task_id, train_splitter, test_splitter,
               device, epochs=10, lr=1e-3, save_path="best_model.pth"):

    # Grow the head for the new classes
    n_new = len(train_splitter.tasks[task_id])
    model.expand_head(n_new)
    model = model.to(device)

    # Create loaders
    train_loader = train_splitter.get_task_loader(task_id)
    seen_loader  = test_splitter.get_seen_loader(task_id)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    history  = {
        "train_loss": [],
        "train_acc":  [],
        "seen_loss":  [],
        "seen_acc":   []
    }

    for epoch in range(epochs):
        print(f"\n  Epoch [{epoch+1}/{epochs}]")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        seen_loss,  seen_acc  = evaluate(model, seen_loader, criterion, device)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Seen  Loss: {seen_loss:.4f}  | Seen  Acc: {seen_acc:.4f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["seen_loss"].append(seen_loss)
        history["seen_acc"].append(seen_acc)

        if seen_acc > best_acc:
            best_acc = seen_acc
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved (seen_acc={best_acc:.4f})")

    return history


def train_incremental (model, device, epochs, train_splitter, test_splitter, learning_rate=1e-3, save_path="best_model.pth"):
  all_history = []
  all_seen_acc = []

  for task_id in range(train_splitter.n_tasks):
      print(f"\n{'='*50}")
      print(f" Task {task_id} — Classes {train_splitter.tasks[task_id]}")
      print(f"{'='*50}")

      history = train_task(
          model, task_id,
          train_splitter, test_splitter,
          device, epochs, learning_rate, save_path
      )

      all_history.append(history)
      all_seen_acc.append(max(history["seen_acc"]))
  # Average incremental accuracy
  aia = sum(all_seen_acc) / len(all_seen_acc)
  return all_history, aia





