

def train_finetuning(model, train_splitter, test_splitter,
                     device, epochs=10, lr=1e-3, save_path="best_model.pth"):

    n_tasks    = train_splitter.n_tasks
    acc_matrix = np.zeros((n_tasks, n_tasks))
    aia_per_task = []
    criterion  = nn.CrossEntropyLoss()

    for task_id in range(n_tasks):
        # Train on new task only
        train_task(model, task_id, train_splitter, test_splitter,
                   device, epochs, lr, save_path)

        # Evaluate on every task seen so far individually
        task_accs = []
        for t in range(task_id + 1):
            loader = test_splitter.get_task_loader(t, shuffle=False)
            _, acc = evaluate(model, loader, criterion, device)
            acc_matrix[t][task_id] = acc
            task_accs.append(acc)
            print(f"    Task {t} acc: {acc:.4f}")
        aia = sum(task_accs) / len(task_accs)
        aia_per_task.append(aia)
        print(f"    AIA after task {task_id}: {aia:.4f}")

    print(f"\n{'='*50}")
    print(f" FINE TUNING RESULTS")
    print(f"{'='*50}")
    print(f" AIA per task : {[f'{a:.3f}' for a in aia_per_task]}")
    print(f" Final AIA    : {sum(aia_per_task)/len(aia_per_task):.4f}")

    return aia_per_task, acc_matrix

def plot_aia(aia_per_task):
    plt.figure(figsize=(8, 5))
    plt.plot(range(len(aia_per_task)), aia_per_task,
             marker='o', color='red', linewidth=2, label='Fine Tuning (baseline)')
    plt.xlabel("Task")
    plt.ylabel("Average Incremental Accuracy")
    plt.title("Catastrophic Forgetting — Fine Tuning Baseline")
    plt.xticks(range(len(aia_per_task)))
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



def plot_acc_matrix(acc_matrix):
    plt.figure(figsize=(7, 6))
    plt.imshow(acc_matrix, vmin=0, vmax=1, cmap='Blues')
    plt.colorbar(label="Accuracy")
    plt.xlabel("Trained up to task")
    plt.ylabel("Evaluated on task")
    plt.title("Accuracy Matrix — Fine Tuning")
    plt.xticks(range(acc_matrix.shape[1]))
    plt.yticks(range(acc_matrix.shape[0]))
    for i in range(acc_matrix.shape[0]):
        for j in range(acc_matrix.shape[1]):
            if acc_matrix[i][j] > 0:
                plt.text(j, i, f"{acc_matrix[i][j]:.2f}",
                         ha='center', va='center', fontsize=9, color='black')
    plt.tight_layout()
    plt.show()



model = IncrementalResNet(freeze_backbone=False)

aia_finetuning, acc_matrix_finetuning = train_finetuning(
    model,
    train_splitter,
    test_splitter,
    device,
    epochs=10,
    lr=1e-3,
    save_path="best_model.pth"
)

plot_aia(aia_finetuning)
plot_acc_matrix(acc_matrix_finetuning)

