
# AIA COMPARISON CURVE

def plot_aia_comparison(results: dict):
    """
    Plots AIA per task for all methods on one figure.
    Args:
        results: dict of {method_name: aia_per_task_list}
    """
    colors = {
        "Fine Tuning"    : "red",
        "Rehearsal"      : "orange",
        "Rehearsal + KD" : "green",
        "Upper Bound"    : "blue",
    }
    markers = {
        "Fine Tuning"    : "X",
        "Rehearsal"      : "s",
        "Rehearsal + KD" : "o",
        "Upper Bound"    : "D",
    }

    plt.figure(figsize=(9, 5))

    for method, aia in results.items():
        color  = colors.get(method, "gray")
        marker = markers.get(method, "o")
        plt.plot(range(len(aia)), aia,
                 marker=marker, color=color,
                 linewidth=2, markersize=7, label=method)

    plt.xlabel("Task ID",                   fontsize=12)
    plt.ylabel("Average Incremental Accuracy", fontsize=12)
    plt.title("AIA Comparison — All Methods", fontsize=14)
    plt.xticks(range(len(list(results.values())[0])))
    plt.ylim(0, 1)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("aia_comparison.png", dpi=150)
    plt.show()
    print("Saved: aia_comparison.png")


# ACCURACY MATRIX HEATMAP

def plot_acc_matrix(acc_matrix, method_name="Method"):
    """
    Plots accuracy heatmap where:
      rows    = task being evaluated
      columns = training step (after which task)
      cell    = accuracy on task i after training up to task j
    """
    n = acc_matrix.shape[0]

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        acc_matrix,
        annot=True, fmt=".2f",
        cmap="Blues", vmin=0, vmax=1,
        linewidths=0.5, linecolor="gray",
        xticklabels=[f"After T{i}" for i in range(n)],
        yticklabels=[f"Task {i}"   for i in range(n)],
    )
    plt.title(f"Accuracy Matrix — {method_name}", fontsize=13)
    plt.xlabel("Trained up to task", fontsize=11)
    plt.ylabel("Evaluated on task",  fontsize=11)
    plt.tight_layout()
    plt.savefig(f"acc_matrix_{method_name.replace(' ', '_')}.png", dpi=150)
    plt.show()
    print(f"Saved: acc_matrix_{method_name}.png")



# FORGETTING CURVE PER TASK

def plot_forgetting(acc_matrix, method_name="Method"):
    """
    For each task, plots how its accuracy evolves over time.
    """
    n = acc_matrix.shape[0]

    plt.figure(figsize=(9, 5))
    for task_id in range(n):
        # Only show accuracy from when the task was first learned
        accs = [acc_matrix[task_id][j] if j >= task_id else None
                for j in range(n)]
        accs_clean = [a for a in accs if a is not None]
        x_vals     = list(range(task_id, n))
        plt.plot(x_vals, accs_clean,
                 marker='o', linewidth=2, label=f"Task {task_id}")

    plt.xlabel("Trained up to task", fontsize=12)
    plt.ylabel("Accuracy",           fontsize=12)
    plt.title(f"Per-Task Forgetting Curve — {method_name}", fontsize=13)
    plt.ylim(0, 1)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"forgetting_{method_name.replace(' ', '_')}.png", dpi=150)
    plt.show()


# ABLATION — BUFFER SIZE

def run_ablation_buffer(train_splitter, test_splitter, device,
                        buffer_sizes=[50, 100, 200, 500, 1000],
                        epochs=10, lr=1e-3):
    """
    Trains rehearsal with different buffer sizes.
    Plots final AIA vs buffer size.
    """
    final_aias = []

    for buf_size in buffer_sizes:
        print(f"\n{'='*40}")
        print(f" Buffer size = {buf_size}")
        print(f"{'='*40}")

        model = IncrementalResNet(freeze_backbone=False)
        aia, _ = train_rehearsal(
            model, train_splitter, test_splitter,
            device, epochs=epochs, lr=lr,
            max_buffer_size=buf_size,
            save_path=f"rehearsal_buf{buf_size}.pth"
        )
        final_aias.append(sum(aia) / len(aia))
        print(f"  Final AIA with buffer {buf_size}: {final_aias[-1]:.4f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(buffer_sizes, final_aias, marker='o', color='orange', linewidth=2)
    for x, y in zip(buffer_sizes, final_aias):
        plt.text(x, y + 0.01, f"{y:.3f}", ha='center', fontsize=9)
    plt.xlabel("Buffer Size",  fontsize=12)
    plt.ylabel("Final AIA",    fontsize=12)
    plt.title("Ablation — Buffer Size vs Final AIA", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("ablation_buffer_size.png", dpi=150)
    plt.show()
    print("Saved: ablation_buffer_size.png")

    return dict(zip(buffer_sizes, final_aias))


# ABLATION — KD TEMPERATURE


def run_ablation_temperature(train_splitter, test_splitter, device,
                             temperatures=[1.0, 2.0, 4.0, 8.0],
                             epochs=10, lr=1e-3):
    """
    Trains Rehearsal + KD with different temperatures.
    Plots final AIA vs temperature.
    """
    final_aias = []

    for T in temperatures:
        print(f"\n{'='*40}")
        print(f" Temperature = {T}")
        print(f"{'='*40}")

        model = IncrementalResNet(freeze_backbone=False)
        aia, _ = train_kd(
            model, train_splitter, test_splitter,
            device, epochs=epochs, lr=lr,
            max_buffer_size=200, T=T, alpha=0.5,
            save_path=f"kd_T{T}.pth"
        )
        final_aias.append(sum(aia) / len(aia))
        print(f"  Final AIA with T={T}: {final_aias[-1]:.4f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(temperatures, final_aias, marker='o', color='green', linewidth=2)
    for x, y in zip(temperatures, final_aias):
        plt.text(x, y + 0.01, f"{y:.3f}", ha='center', fontsize=9)
    plt.xlabel("Temperature (T)", fontsize=12)
    plt.ylabel("Final AIA",       fontsize=12)
    plt.title("Ablation — KD Temperature vs Final AIA", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("ablation_temperature.png", dpi=150)
    plt.show()
    print("Saved: ablation_temperature.png")

    return dict(zip(temperatures, final_aias))



# FINAL SUMMARY TABLE

def print_summary_table(results: dict):
    """
    Prints a clean comparison table of all methods.

    Args:
        results: dict of {method_name: aia_per_task_list}
    """
    print("\n" + "="*65)
    print(f"  {'Method':<22} {'AIA per task':<30} {'Final AIA':>8}")
    print("="*65)

    for method, aia in results.items():
        aia_str   = "  ".join([f"{a:.3f}" for a in aia])
        final_aia = sum(aia) / len(aia)
        print(f"  {method:<22} {aia_str:<30} {final_aia:>8.4f}")

    print("="*65)



