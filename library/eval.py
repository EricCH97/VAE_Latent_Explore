
def evaluate(model, loader, device, save_plot=False):
    model.eval()
    all_true_energy = []
    all_pred_energy = []
    all_true_edge = []
    all_pred_edge = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            node_pred, edge_pred, energy_pred, _, _, _ = model(batch)
            
            # Energy prediction evaluation
            all_pred_energy.extend(energy_pred.cpu().numpy().flatten())
            all_true_energy.extend(batch.y.cpu().numpy().flatten())
            
            # Edge distance evaluation
            edge_target_dist = batch.edge_target[:, -1]  # Distance is last component
            edge_target_dist = edge_target_dist.clamp(0.0, CUTOFF)  # Same clamp as in training
            all_true_edge.extend(edge_target_dist.cpu().numpy().flatten())
            all_pred_edge.extend(edge_pred.squeeze(-1).cpu().numpy().flatten())
    
    # Energy metrics
    all_true_energy = np.array(all_true_energy)
    all_pred_energy = np.array(all_pred_energy)
    energy_mse = mean_squared_error(all_true_energy, all_pred_energy)
    energy_rmse = np.sqrt(energy_mse)
    energy_r2 = r2_score(all_true_energy, all_pred_energy)
    
    # Edge metrics
    all_true_edge = np.array(all_true_edge)
    all_pred_edge = np.array(all_pred_edge)
    edge_mse = mean_squared_error(all_true_edge, all_pred_edge)
    edge_rmse = np.sqrt(edge_mse)
    edge_r2 = r2_score(all_true_edge, all_pred_edge)
    
    if save_plot:
        # Energy prediction scatter plot
        plt.figure(figsize=(6, 6))
        plt.scatter(all_true_energy, all_pred_energy, alpha=0.5, label='Energy')
        lims = [min(all_true_energy.min(), all_pred_energy.min()),
                max(all_true_energy.max(), all_pred_energy.max())]
        plt.plot(lims, lims, 'r--', label='Ideal')
        plt.xlabel('True Energy')
        plt.ylabel('Predicted Energy')
        plt.title(f"Energy Prediction (RMSE={energy_rmse:.4f}, R2={energy_r2:.4f})")
        plt.legend()
        save_name = f"{NAME}_energy_scatter.png"
        plt.savefig(save_name, dpi=120)
        plt.close()
        
        # Edge distance scatter plot
        plt.figure(figsize=(6, 6))
        # Plot sample of points if there are too many
        max_points = 5000
        if len(all_true_edge) > max_points:
            indices = np.random.choice(len(all_true_edge), max_points, replace=False)
            plot_true = all_true_edge[indices]
            plot_pred = all_pred_edge[indices]
        else:
            plot_true = all_true_edge
            plot_pred = all_pred_edge
            
        plt.scatter(plot_true, plot_pred, alpha=0.5, s=2, label='Edge Distance')
        lims = [0, CUTOFF]
        plt.plot(lims, lims, 'r--', label='Ideal')
        plt.xlabel('True Distance')
        plt.ylabel('Predicted Distance')
        plt.title(f"Edge Distance (RMSE={edge_rmse:.4f}, R2={edge_r2:.4f})")
        plt.legend()
        save_name = f"{NAME}_edge_scatter.png"
        plt.savefig(save_name, dpi=120)
        plt.close()
        
        print(f"Scatter plots saved to {NAME}_energy_scatter.png and {NAME}_edge_scatter.png")
    
    # Return both energy and edge metrics
    return energy_rmse, energy_r2, edge_rmse, edge_r2
