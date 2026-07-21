
# ENTRY POINT


# collecting results
results = {
    "Fine Tuning"    : aia_finetuning,
    "Rehearsal"      : aia_rehearsal,
    "Rehearsal + KD" : aia_kd,
}

plot_aia_comparison(results)

# accuracy matrices
plot_acc_matrix(acc_matrix_finetuning, method_name="Fine Tuning")
plot_acc_matrix(acc_matrix_rehearsal,  method_name="Rehearsal")
plot_acc_matrix(acc_matrix_kd,         method_name="Rehearsal + KD")

# forgetting curves
plot_forgetting(acc_matrix_finetuning, method_name="Fine Tuning")
plot_forgetting(acc_matrix_rehearsal,  method_name="Rehearsal")
plot_forgetting(acc_matrix_kd,         method_name="Rehearsal + KD")

# ablation studies
buffer_results = run_ablation_buffer(
    train_splitter, test_splitter, device,
    buffer_sizes=[50, 100, 200],
    epochs=10
)

temperature_results = run_ablation_temperature(
    train_splitter, test_splitter, device,
    temperatures=[1, 2, 4],
    epochs=10
)

# summary table
print_summary_table(results)
