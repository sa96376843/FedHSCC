# metrics_tracker.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import os


class TheoryValidationTracker:
    """
    Tracker for validating theoretical assumptions and theorems.
    Tracks:
    1. kappa_empirical: validates Assumption 1
    2. lambda_min: validates Theorem 2
    """

    def __init__(self, n_parties, n_rounds, save_dir='./theory_validation'):
        self.n_parties = n_parties
        self.n_rounds = n_rounds
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Storage for kappa values: [n_rounds, n_parties]
        self.kappa_history = np.zeros((n_rounds, n_parties))

        # Storage for lambda_min values: [n_rounds, n_parties]
        self.lambda_min_history = np.zeros((n_rounds, n_parties))

        # Storage for effective rank: [n_rounds, n_parties]
        self.erank_history = np.zeros((n_rounds, n_parties))

    def compute_kappa_empirical(self, features, epsilon=1e-8):
        """
        Compute kappa_empirical = (1/N^2) * sum_{i,j} |<z_i, zeta> * <z_j, zeta>|
        where zeta is the eigenvector corresponding to the smallest eigenvalue.

        Args:
            features: torch.Tensor of shape [N, d]
        Returns:
            kappa: float
        """
        N, d = features.shape
        if N <= 1 or d <= 1:
            return 0.0

        # Center and normalize features
        features_centered = features - features.mean(dim=0, keepdim=True)
        features_std = features_centered.std(dim=0, keepdim=True) + epsilon
        features_norm = features_centered / features_std

        # Compute covariance matrix
        cov_mat = torch.mm(features_norm.T, features_norm) / (N - 1)

        # Compute eigenvalues and eigenvectors
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(cov_mat)
            # Get the eigenvector corresponding to smallest eigenvalue (collapse direction)
            zeta = eigenvectors[:, 0]  # First column = smallest eigenvalue

            # Compute projections: <z_i, zeta>
            projections = torch.mv(features_norm, zeta)  # [N]

            # Compute kappa = (1/N^2) * sum_{i,j} |<z_i, zeta> * <z_j, zeta>|
            # This is equivalent to sum of absolute values of outer product
            outer_prod = torch.outer(projections, projections)  # [N, N]
            kappa = torch.abs(outer_prod).mean().item()

            return kappa
        except:
            return 0.0

    def compute_lambda_min(self, features, epsilon=1e-8):
        """
        Compute the smallest eigenvalue of the feature covariance matrix.

        Args:
            features: torch.Tensor of shape [N, d]
        Returns:
            lambda_min: float
        """
        N, d = features.shape
        if N <= 1 or d <= 1:
            return 0.0

        # Center features
        features_centered = features - features.mean(dim=0, keepdim=True)

        # Compute covariance matrix
        cov_mat = torch.mm(features_centered.T, features_centered) / N

        # Compute smallest eigenvalue
        try:
            eigenvalues = torch.linalg.eigvalsh(cov_mat)
            lambda_min = eigenvalues[0].item()
            return max(lambda_min, 0.0)  # Ensure non-negative
        except:
            return 0.0

    def compute_effective_rank(self, features, epsilon=1e-8):
        """
        Compute effective rank: erank(Σ) = exp(-sum p_i log p_i)
        where p_i = λ_i / sum λ_j

        Args:
            features: torch.Tensor of shape [N, d]
        Returns:
            erank: float
        """
        N, d = features.shape
        if N <= 1 or d <= 1:
            return 0.0

        # Center features
        features_centered = features - features.mean(dim=0, keepdim=True)

        # Compute covariance matrix
        cov_mat = torch.mm(features_centered.T, features_centered) / N

        # Compute eigenvalues
        try:
            eigenvalues = torch.linalg.eigvalsh(cov_mat)
            eigenvalues = eigenvalues[eigenvalues > epsilon]  # Filter out near-zero

            # Normalize to get probabilities
            p = eigenvalues / eigenvalues.sum()

            # Compute entropy
            entropy = -(p * torch.log(p + epsilon)).sum()
            erank = torch.exp(entropy).item()

            return erank
        except:
            return 0.0

    def update(self, comm_round, party_id, features):
        """
        Update metrics for a given round and party.

        Args:
            comm_round: int
            party_id: int
            features: torch.Tensor of shape [N, d]
        """
        if comm_round >= self.n_rounds or party_id >= self.n_parties:
            return

        # Move to CPU for computation
        features = features.detach().cpu()

        # Compute metrics
        kappa = self.compute_kappa_empirical(features)
        lambda_min = self.compute_lambda_min(features)
        erank = self.compute_effective_rank(features)

        # Store
        self.kappa_history[comm_round, party_id] = kappa
        self.lambda_min_history[comm_round, party_id] = lambda_min
        self.erank_history[comm_round, party_id] = erank

    def plot_kappa_validation(self, alpha_value, method_name='FedHSCC'):
        """
        Plot kappa evolution over rounds.
        Figure for validating Assumption 1.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        rounds = np.arange(self.n_rounds)

        # Compute mean and std across parties
        kappa_mean = self.kappa_history.mean(axis=1)
        kappa_min = self.kappa_history.min(axis=1)
        kappa_max = self.kappa_history.max(axis=1)

        # Plot
        ax.plot(rounds, kappa_mean, linewidth=2, label=f'{method_name} (mean)', color='#FF6B35')
        ax.fill_between(rounds, kappa_min, kappa_max, alpha=0.3, color='#FF6B35',
                        label=f'{method_name} (min-max range)')

        # Add horizontal line at empirical lower bound
        if kappa_min.min() > 0:
            ax.axhline(y=kappa_min.min(), color='red', linestyle='--', linewidth=1.5,
                       label=f'Empirical κ_min = {kappa_min.min():.3f}')

        ax.set_xlabel('Communication Rounds', fontsize=14)
        ax.set_ylabel(r'$\kappa_{\mathrm{empirical}}$', fontsize=14)
        ax.set_title(f'Validation of Assumption 1: {method_name} (α={alpha_value})', fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'kappa_validation_{method_name}_alpha{alpha_value}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved kappa validation plot to {save_path}")
        print(f"  κ_empirical range: [{kappa_min.min():.4f}, {kappa_max.max():.4f}]")
        print(f"  κ_empirical mean: {kappa_mean.mean():.4f}")

    def plot_lambda_min_evolution(self, alpha_value, method_name='FedHSCC', delta_min=None):
        """
        Plot lambda_min evolution over rounds.
        Figure for validating Theorem 2.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        rounds = np.arange(self.n_rounds)

        # Compute mean and std across parties
        lambda_mean = self.lambda_min_history.mean(axis=1)
        lambda_min = self.lambda_min_history.min(axis=1)
        lambda_max = self.lambda_min_history.max(axis=1)

        # Plot
        ax.plot(rounds, lambda_mean, linewidth=2, label=f'{method_name} (mean)', color='#FF6B35')
        ax.fill_between(rounds, lambda_min, lambda_max, alpha=0.3, color='#FF6B35',
                        label=f'{method_name} (min-max range)')

        # Add theoretical lower bound if provided
        if delta_min is not None:
            ax.axhline(y=delta_min, color='red', linestyle='--', linewidth=2,
                       label=f'Theoretical δ_min = {delta_min:.3f}')

        # Add empirical lower bound
        empirical_min = lambda_min.min()
        if empirical_min > 0:
            ax.axhline(y=empirical_min, color='green', linestyle=':', linewidth=1.5,
                       label=f'Empirical min = {empirical_min:.3f}')

        ax.set_xlabel('Communication Rounds', fontsize=14)
        ax.set_ylabel(r'$\lambda_{\min}(\Sigma_k^{(t)})$', fontsize=14)
        ax.set_title(f'Validation of Theorem 2: {method_name} (α={alpha_value})', fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'lambda_min_evolution_{method_name}_alpha{alpha_value}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved lambda_min evolution plot to {save_path}")
        print(f"  λ_min range: [{lambda_min.min():.6f}, {lambda_max.max():.6f}]")
        print(f"  λ_min mean: {lambda_mean.mean():.6f}")

    def plot_effective_rank(self, alpha_value, method_name='FedHSCC'):
        """
        Plot effective rank evolution over rounds.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        rounds = np.arange(self.n_rounds)

        # Compute mean across parties
        erank_mean = self.erank_history.mean(axis=1)
        erank_min = self.erank_history.min(axis=1)
        erank_max = self.erank_history.max(axis=1)

        # Plot
        ax.plot(rounds, erank_mean, linewidth=2, label=f'{method_name} (mean)', color='#4ECDC4')
        ax.fill_between(rounds, erank_min, erank_max, alpha=0.3, color='#4ECDC4',
                        label=f'{method_name} (min-max range)')

        ax.set_xlabel('Communication Rounds', fontsize=14)
        ax.set_ylabel('Effective Rank', fontsize=14)
        ax.set_title(f'Effective Rank Evolution: {method_name} (α={alpha_value})', fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'erank_evolution_{method_name}_alpha{alpha_value}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved effective rank plot to {save_path}")
        print(f"  Effective rank range: [{erank_min.min():.2f}, {erank_max.max():.2f}]")
        print(f"  Final effective rank: {erank_mean[-1]:.2f}")

    def save_metrics(self):
        """Save all metrics to numpy files."""
        np.save(os.path.join(self.save_dir, 'kappa_history.npy'), self.kappa_history)
        np.save(os.path.join(self.save_dir, 'lambda_min_history.npy'), self.lambda_min_history)
        np.save(os.path.join(self.save_dir, 'erank_history.npy'), self.erank_history)
        print(f"Saved metrics to {self.save_dir}")