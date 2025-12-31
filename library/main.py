
###############################################################################
# 8. Main
###############################################################################
def main():
    # A) Load & Prepare Data
    path = 'NewData'
    temps = ["700K", "720K", "960K", "1000K"]  # example subfolders

    positions_list = []
    types_list = []
    all_energies = []

    for temp in temps:
        pos_path = f"{path}/{temp}/Positions_{temp}"
        energy_path = f"{path}/{temp}/EAM_Energies_7.6Ang"

        temp_pos, temp_atom = load_pos(pos_path)
        temp_eng = open_energy(energy_path)

        sample_count = min(10000, temp_pos.shape[0])
        sample_indices = np.random.choice(temp_pos.shape[0], size=sample_count, replace=False)

        positions_list.append(temp_pos[sample_indices])
        types_list.append(temp_atom[sample_indices])
        all_energies.append(temp_eng[sample_indices])

    positions = np.vstack(positions_list)      # [total_samples, num_nodes, 3]
    atom_types = np.vstack(types_list)           # [total_samples, num_nodes]
    energies = np.concatenate(all_energies, 0)

    e_min = energies.min()
    e_max = energies.max()
    energies = (energies - e_min) / (e_max - e_min) * 100

    data_list = []
    for pos, e, t in zip(positions, energies, atom_types):
        data_list.append((
            torch.tensor(pos, dtype=torch.float32),
            torch.tensor(e,   dtype=torch.float32),
            torch.tensor(t,   dtype=torch.long),
            torch.tensor([BOX_SIZE]*3, dtype=torch.float32)
        ))

    train_data, test_data = train_test_split(data_list, test_size=0.2, random_state=42)
    train_dataset = GlassDataset(train_data)
    test_dataset  = GlassDataset(test_data)

    train_loader = DataLoader(train_dataset,
                              batch_size=64,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)
    test_loader  = DataLoader(test_dataset,
                              batch_size=64,
                              shuffle=False,
                              num_workers=4,
                              pin_memory=True)

    # Initialize results list to track performance across different dimensions
    results = []
    
    # Get number of atom types for model initialization
    num_atom_types = int(atom_types.max()) + 1
    num_nodes = atom_types.shape[1]

        # Dimensions to test
    DIMS = [2, 5, 10, 32]
    
    # Cycle through different dimension combinations
    for di in DIMS:
        
        edge_hidden = di
        latent_dim = di
    
        print(f"\n=== Training model with latent_dim={latent_dim}, edge_hidden={edge_hidden} ===")
        
        # Set model name for this configuration
        current_model_name = f"{NAME}_latent{latent_dim}_edge{edge_hidden}"
        
        # B) Initialize Model for this configuration
        model = CombinedVAE(
            node_dim=num_atom_types,
            hidden_dim=256,
            latent_dim=latent_dim,
            num_nodes=num_nodes,
            edge_dim=4,
            edge_hidden=edge_hidden
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-6)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                        patience=5, min_lr=1e-6, verbose=True)

        # C) Training Loop
        patience = 30
        best_val_energy_rmse = float('inf')
        best_val_edge_rmse = float('inf')
        no_improve_count = 0
        epochs = 50  # Reduced for the cycle test
        best_model_state = None

        for epoch in range(epochs):
            # Gradually increase edge weight as training progresses
            current_edge_weight = min(10.0 + epoch, 50.0)  # Gradually increase up to 50
            
            total_loss, total_node, total_edge, total_kl, total_e, total_rdf = 0, 0, 0, 0, 0, 0
            for batch in train_loader:
                loss_val, node_l, edge_l, kl_l, e_l, rdf_l = train_step(
                    model, optimizer, batch, device,
                    alpha_node=1.0,
                    alpha_edge=current_edge_weight,
                    alpha_energy=300.0,
                    beta_kl=1e-4,
                    alpha_rdf=1e3
                )
                total_loss += loss_val
                total_node += node_l
                total_edge += edge_l
                total_kl   += kl_l
                total_e    += e_l
                total_rdf  += rdf_l

            num_batches = len(train_loader)
            avg_loss = total_loss / num_batches
            avg_node = total_node / num_batches
            avg_edge = total_edge / num_batches
            avg_kl   = total_kl   / num_batches
            avg_e    = total_e    / num_batches
            avg_rdf  = total_rdf  / num_batches

            # Validation phase
            val_energy_rmse, val_energy_r2, val_edge_rmse, val_edge_r2 = evaluate(
                model, test_loader, device, 
                save_plot=(epoch % 20 == 0)  # Less frequent plotting
            )
            
            # Schedule based on energy RMSE
            scheduler.step(val_energy_rmse)
            
            # Track improvement in both energy and edge metrics
            energy_improved = val_energy_rmse < best_val_energy_rmse * 0.999
            edge_improved = val_edge_rmse < best_val_edge_rmse * 0.999
            
            if energy_improved or edge_improved:
                if energy_improved:
                    best_val_energy_rmse = val_energy_rmse
                    print(f"[Epoch {epoch+1}] ** Improved Energy RMSE to {val_energy_rmse:.4f}")
                if edge_improved:
                    best_val_edge_rmse = val_edge_rmse
                    print(f"[Epoch {epoch+1}] ** Improved Edge RMSE to {val_edge_rmse:.4f}")
                    
                no_improve_count = 0
                best_model_state = model.state_dict().copy()
            else:
                no_improve_count += 1
                if no_improve_count >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1}!")
                    break

            print(f"Epoch {epoch+1}/{epochs}, Loss={avg_loss:.4f}, Node={avg_node:.4f}, "
                    f"Edge={avg_edge:.4f}, KL={avg_kl:.6f}, E={avg_e:.4f}, RDF={avg_rdf:.4f}")
            print(f"Validation: Energy RMSE={val_energy_rmse:.4f}, R2={val_energy_r2:.4f} | "
                    f"Edge RMSE={val_edge_rmse:.4f}, R2={val_edge_r2:.4f}")

        # D) Evaluate Final / Best Model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            torch.save(model.state_dict(), f"{current_model_name}_best_model.pth")
            print(f"Best model saved to {current_model_name}_best_model.pth")

        final_energy_rmse, final_energy_r2, final_edge_rmse, final_edge_r2 = evaluate(
            model, test_loader, device, save_plot=True
        )
        
        # Store results for this configuration
        results.append({
            'latent_dim': latent_dim,
            'edge_hidden': edge_hidden,
            'energy_rmse': final_energy_rmse,
            'energy_r2': final_energy_r2,
            'edge_rmse': final_edge_rmse,
            'edge_r2': final_edge_r2,
            'model_name': current_model_name
        })
        
        print(f"Final Test: Energy RMSE={final_energy_rmse:.4f}, R2={final_energy_r2:.4f} | "
                f"Edge RMSE={final_edge_rmse:.4f}, R2={final_edge_r2:.4f}")
        
        # Clear some GPU memory
        del model
        torch.cuda.empty_cache()
    
    # Print summary of all results
    print("\n\n======= DIMENSION CYCLE RESULTS =======")
    print("Latent Dim | Edge Hidden | Energy RMSE | Energy R2  | Edge RMSE  | Edge R2")
    print("--------------------------------------------------------------------------")
    for res in results:
        print(f"{res['latent_dim']:^10} | {res['edge_hidden']:^11} | {res['energy_rmse']:^11.4f} | {res['energy_r2']:^10.4f} | {res['edge_rmse']:^10.4f} | {res['edge_r2']:^7.4f}")
    
    # Find best configuration for energy prediction
    best_energy_idx = np.argmin([res['energy_rmse'] for res in results])
    best_energy_config = results[best_energy_idx]
    
    # Find best configuration for edge prediction
    best_edge_idx = np.argmin([res['edge_rmse'] for res in results])
    best_edge_config = results[best_edge_idx]
    
    print("\nBest configuration for energy prediction:")
    print(f"Latent Dim: {best_energy_config['latent_dim']}, Edge Hidden: {best_energy_config['edge_hidden']}")
    print(f"Energy RMSE: {best_energy_config['energy_rmse']:.4f}, R2: {best_energy_config['energy_r2']:.4f}")
    print(f"Model: {best_energy_config['model_name']}_best_model.pth")
    
    print("\nBest configuration for edge prediction:")
    print(f"Latent Dim: {best_edge_config['latent_dim']}, Edge Hidden: {best_edge_config['edge_hidden']}")
    print(f"Edge RMSE: {best_edge_config['edge_rmse']:.4f}, R2: {best_edge_config['edge_r2']:.4f}")
    print(f"Model: {best_edge_config['model_name']}_best_model.pth")
    
    print("\nTraining complete.")

if __name__ == "__main__":
    main()