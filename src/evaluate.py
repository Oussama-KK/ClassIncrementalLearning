
def evaluate (model, loader, criterion, device):
  model.eval()
  running_loss = 0
  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in tqdm(loader, desc= "evaluating"):
      images, labels = images.to(device), labels.to(device)
      outputs = model(images)
      loss = criterion(outputs, labels)
      running_loss += loss.item()
      _, predicted = torch.max(outputs, 1)
      total += labels.size(0)
      correct += (predicted == labels).sum().item()

  epoch_loss = running_loss / len(loader)
  epoch_acc  = correct / total
  return epoch_loss, epoch_acc


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
