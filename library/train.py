
def train_step(model, optimizer, batch, device,
               alpha_node=1.0, alpha_edge=100.0, alpha_energy=300.0,
               beta_kl=1e-4, alpha_rdf=1e3):
    model.train()
    batch = batch.to(device)
    optimizer.zero_grad()
    node_pred, edge_pred, energy_pred, mu, logvar, pos_pred = model(batch)
    loss_tuple = vae_loss_function_with_rdf(node_pred, batch, edge_pred, mu, logvar,
                                             energy_pred, pos_pred,
                                             alpha_node, alpha_edge, alpha_energy,
                                             beta_kl, alpha_rdf, box_size=BOX_SIZE)
    loss, node_l, edge_l, kl_l, e_l, rdf_l = loss_tuple
    loss.backward()
    # Add gradient clipping to prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item(), node_l.item(), edge_l.item(), kl_l.item(), e_l.item(), rdf_l.item()
