

def knowledge_distillation_loss(student_logits, teacher_logits, T=2.0):
    """
    Computes KL divergence between student and teacher soft probabilities.
    T (temperature) softens the distributions for more knowledge transfer.
    """
    soft_student = F.log_softmax(student_logits / T, dim=1)
    soft_teacher = F.softmax(teacher_logits    / T, dim=1)
    return F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (T ** 2)


# TRAIN ONE EPOCH WITH KD

def train_one_epoch_kd(model, teacher, loader, optimizer, device,
                       n_old_classes, T=2.0, alpha=0.5):
    """
    One training epoch combining:
      - CE loss on new class outputs  (learn new classes)
      - KD loss on old class outputs  (preserve old knowledge via teacher)

    Args:
        n_old_classes : number of classes the teacher knows
        T             : distillation temperature
        alpha         : weight of KD loss (1-alpha = weight of CE loss)
    """
    model.train()
    teacher.eval()

    running_loss = 0.0
    correct      = 0
    total        = 0
    ce_criterion = nn.CrossEntropyLoss()

    for images, labels in tqdm(loader, desc="  Training"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Full forward pass through student
        student_logits = model(images)

        # CE loss — only on new class outputs vs true labels
        ce_loss = ce_criterion(student_logits, labels)

        # KD loss — only if there are old classes to distill
        if n_old_classes > 0:
            with torch.no_grad():
                teacher_logits = teacher(images)[:, :n_old_classes]
            kd_loss = knowledge_distillation_loss(
                student_logits[:, :n_old_classes], teacher_logits, T
            )
            loss = (1 - alpha) * ce_loss + alpha * kd_loss
        else:
            # First task — no old classes, no KD
            loss = ce_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted  = torch.max(student_logits, 1)
        total        += labels.size(0)
        correct      += (predicted == labels).sum().item()

    return running_loss / len(loader), correct / total


# TRAIN ONE TASK WITH REHEARSAL + KD

def train_task_kd(model, task_id, train_splitter, test_splitter,
                  memory_buffer, device, epochs=10, lr=1e-3,
                  T=2.0, alpha=0.5, save_path="best_kd.pth"):
    """
    Trains one incremental task using Rehearsal + Knowledge Distillation.
    Freezes teacher before training, combines new data with memory buffer,
    applies combined CE + KD loss, then updates the memory buffer.
    """

    # Number of old classes the teacher knows before expanding
    n_old_classes = model.n_classes

    # Freeze teacher copy before expanding the head
    teacher = copy.deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher = teacher.to(device)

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

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    history  = {"train_loss": [], "train_acc": [], "seen_loss": [], "seen_acc": []}

    for epoch in range(epochs):
        print(f"\n  Epoch [{epoch+1}/{epochs}]")

        train_loss, train_acc = train_one_epoch_kd(
            model, teacher, train_loader, optimizer, device,
            n_old_classes, T, alpha
        )
        seen_loss, seen_acc = evaluate(
            model, seen_loader, nn.CrossEntropyLoss(), device
        )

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

    # Update memory buffer after training
    memory_buffer.update(
        dataset       = train_splitter.dataset,
        new_class_ids = train_splitter.tasks[task_id],
        class_to_idx  = train_splitter.class_to_idx
    )
    print(f"  Buffer updated → {len(memory_buffer)} samples | {len(memory_buffer.buffer)} classes")

    return history


# FULL INCREMENTAL KD LOOP

def train_kd(model, train_splitter, test_splitter,
             device, epochs=10, lr=1e-3, max_buffer_size=200,
             T=2.0, alpha=0.5, save_path="best_kd.pth"):
    """
    Full incremental loop with Rehearsal + Knowledge Distillation.
    Returns AIA per task and accuracy matrix.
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

        train_task_kd(model, task_id, train_splitter, test_splitter,
                      memory_buffer, device, epochs, lr, T, alpha, save_path)

        # Evaluate on each seen task individually
        task_accs = []
        for t in range(task_id + 1):
            loader = test_splitter.get_task_loader(t, shuffle=False)
            _, acc = evaluate(model, loader, criterion, device)
            acc_matrix[t][task_id] = acc
            task_accs.append(acc)
            print(f"    Task {t} acc: {acc:.4f}")

        aia = sum(task_accs) / len(task_accs)
        aia_per_task.append(aia)
        print(f"    AIA: {aia:.4f}")

    # Summary
    print(f"\n{'='*50}")
    print(f" REHEARSAL + KD RESULTS (buffer={max_buffer_size}, T={T}, alpha={alpha})")
    print(f"{'='*50}")
    print(f" AIA per task : {[f'{a:.3f}' for a in aia_per_task]}")
    print(f" Final AIA    : {sum(aia_per_task)/len(aia_per_task):.4f}")

    return aia_per_task, acc_matrix

model = IncrementalResNet(freeze_backbone=False)

aia_kd, acc_matrix_kd = train_kd(
    model,
    train_splitter,
    test_splitter,
    device,
    epochs          = 10,
    lr              = 1e-3,
    max_buffer_size = 200,
    T               = 2.0,
    alpha           = 0.5,
    save_path       = "best_kd.pth"
)
