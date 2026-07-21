
class MemoryBuffer:
    """
    Fixed-size memory buffer that stores a small number of exemplars
    per class. Rebalances automatically as new classes arrive so the
    total never exceeds max_size.
    """

    def __init__(self, max_size=200):
        self.max_size = max_size
        self.buffer   = {}   # list of sample indices

    def update(self, dataset, new_class_ids, class_to_idx):
        """
        Called after each task.
        1. Rebalances old classes to free up slots.
        2. Adds exemplars for the new classes.

        Args:
            dataset       : the full training dataset
            new_class_ids : list of new class ids from the current task
            class_to_idx  : TaskSplitter.class_to_idx give all indices for classes
        """
        # Add new classes with empty lists first
        for c in new_class_ids:
            self.buffer[c] = []

        # How many samples each class gets after rebalancing
        n_classes   = len(self.buffer)
        per_class   = self.max_size // n_classes

        # Rebalance all classes (old + new) to per_class samples
        for c in self.buffer:
            all_indices = class_to_idx[c]
            selected    = np.random.choice(all_indices, size=min(per_class, len(all_indices)), replace=False)
            self.buffer[c] = selected.tolist()

    def get_dataset(self, dataset):
        """
        Returns a Subset of the dataset containing all buffered exemplars.
        Used to combine with new task data via ConcatDataset.
        """
        all_indices = []
        for indices in self.buffer.values():
            all_indices += indices
        return Subset(dataset, all_indices)

    def __len__(self):
        """ Returns total number of samples currently in the buffer. """
        return sum(len(v) for v in self.buffer.values())

# TRAIN ONE TASK WITH REHEARSAL


def train_task_rehearsal(model, task_id, train_splitter, test_splitter,
                         memory_buffer, device, epochs=10, lr=1e-3,
                         save_path="best_rehearsal.pth"):
    """
    Trains the model on one incremental task using rehearsal.
    Combines new task data with memory buffer exemplars before training.
    Updates the memory buffer after training.
    """

    # Grow head for new classes
    n_new = len(train_splitter.tasks[task_id])
    model.expand_head(n_new)
    model = model.to(device)

    # New task data
    new_dataset = Subset(
        train_splitter.dataset,
        train_splitter._get_indices(train_splitter.tasks[task_id])
    )

    # Combine new data + memory buffer (empty on first task)
    if len(memory_buffer) > 0:
        combined_dataset = ConcatDataset([new_dataset, memory_buffer.get_dataset(train_splitter.dataset)])
    else:
        combined_dataset = new_dataset

    train_loader = DataLoader(combined_dataset, batch_size=64, shuffle=True)
    seen_loader  = test_splitter.get_seen_loader(task_id)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    history  = {"train_loss": [], "train_acc": [], "seen_loss": [], "seen_acc": []}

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
            print(f"  Best model saved (seen_acc={best_acc:.4f})")

    # Update memory buffer after training on this task
    memory_buffer.update(
        dataset      = train_splitter.dataset,
        new_class_ids= train_splitter.tasks[task_id],
        class_to_idx = train_splitter.class_to_idx
    )
    print(f"  Buffer updated → {len(memory_buffer)} samples across {len(memory_buffer.buffer)} classes")

    return history

# INCREMENTAL REHEARSAL LOOP


def train_rehearsal(model, train_splitter, test_splitter,
                    device, epochs=10, lr=1e-3,
                    max_buffer_size=200, save_path="best_rehearsal.pth"):
    """
    Runs the full incremental training loop with rehearsal.
    Returns AIA per task and the accuracy matrix for plotting.
    """

    n_tasks       = train_splitter.n_tasks
    acc_matrix    = np.zeros((n_tasks, n_tasks))
    aia_per_task  = []
    memory_buffer = MemoryBuffer(max_size=max_buffer_size)
    criterion     = nn.CrossEntropyLoss()

    for task_id in range(n_tasks):
        print(f"\n{'='*50}")
        print(f" Task {task_id} — Classes {train_splitter.tasks[task_id]}")
        print(f"{'='*50}")

        train_task_rehearsal(model, task_id, train_splitter, test_splitter,
                             memory_buffer, device, epochs, lr, save_path)

        # Evaluate on each seen task individually to fill acc_matrix
        task_accs = []
        for t in range(task_id + 1):
            loader     = test_splitter.get_task_loader(t, shuffle=False)
            _, acc     = evaluate(model, loader, criterion, device)
            acc_matrix[t][task_id] = acc
            task_accs.append(acc)
            print(f"    Task {t} acc: {acc:.4f}")

        aia = sum(task_accs) / len(task_accs)
        aia_per_task.append(aia)
        print(f"    AIA: {aia:.4f}")

    # Summary
    print(f"\n{'='*50}")
    print(f" REHEARSAL RESULTS (buffer={max_buffer_size})")
    print(f"{'='*50}")
    print(f" AIA per task : {[f'{a:.3f}' for a in aia_per_task]}")
    print(f" Final AIA    : {sum(aia_per_task)/len(aia_per_task):.4f}")

    return aia_per_task, acc_matrix


# ENTRY POINT

model = IncrementalResNet(freeze_backbone=False)

aia_rehearsal, acc_matrix_rehearsal = train_rehearsal(
    model,
    train_splitter,
    test_splitter,
    device,
    epochs          = 10,
    lr              = 1e-3,
    max_buffer_size = 200,
    save_path       = "best_rehearsal.pth"
)
