# %%
"""
This script implements a heterogeneous graph neural network (GNN) pipeline using PyTorch Geometric.
It includes:
    - Data initialization and loading from preprocessed files.
    - Definition of a heterogeneous GNN model (with SAGE and GAT variants).
    - Training, validation, and testing functions for the GNN.
    - Functions to perform hyperparameter tuning with Optuna.
    - Examples for training GNNs on different subsets of the graph (nuclear family, school, neighbors).
    
Dependencies:
    - torch, torch_geometric, numpy, pandas, scipy, optuna, joblib, pickle
    - config (custom configuration file)
"""

# %%
# =============================================================================
# Section 1: Imports
# =============================================================================
import sys
import pickle
from itertools import combinations
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             log_loss, roc_auc_score, precision_score,
                             recall_score, f1_score)
import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_contour,
    plot_param_importances,
    plot_slice,
    plot_edf,
)
import joblib

# PyTorch Geometric imports
from torch_geometric.nn import (HeteroConv, SAGEConv, GATv2Conv,
                                GraphConv)
from torch_geometric.utils.embedding import get_embeddings

# Custom modules
import config as f


# %%
# =============================================================================
# Section 2: Data Initialization
# =============================================================================
# Specify columns to keep from the heterogeneous graph data.
cols_keep: List[str] = [
    "minmax_ind_birth_year", "minmax_ind_migration_generation",
    "other_ind_gender_male", "other_ind_disability_binary",
    "other_ind_wpogewicht", "other_ind_sbo", "minmax_siblings_n_known",
    "other_parent_father_known", "other_parent_mother_known",
    "minmax_house_n_income", "other_house_mean_income_rank",
    "other_house_sum_income_rank", "minmax_grandparents_n_known",
    "other_grandparents_same_gemeente", "continuous_school_class_size",
    "continuous_school_mean_class_size", "continuous_log_school_urbanity",
    "other_school_mean_parents_with_income"
]

# Load heterogeneous graph data.
with open("../data_final/data_final_gnn.pickle", "rb") as file:
    data = pickle.load(file)

# Check for missing values in node features.
person_missing = np.sum(np.isnan(data["person"].x.detach().numpy()))
child_missing = np.sum(np.isnan(data["child"].x.detach().numpy()))
print(f"Missing in person.x: {person_missing}, child.x: {child_missing}")

# %%
# =============================================================================
# Section 3: GNN Model Definition
# =============================================================================
class HeteroGNN(nn.Module):
    """
    A heterogeneous GNN module that supports different convolutional layers.
    
    Parameters
    ----------
    hidden_channels : int
        Number of hidden channels.
    out_channels : int
        Number of output channels.
    dropout : float
        Dropout probability.
    layer : str
        Type of convolutional layer to use. Options: 'SAGE', 'SAGE_mixed', 'GAT'.
    edge_types : List[Tuple[str, str, str]]
        List of edge type tuples.
    aggr : str, optional
        Aggregation method for HeteroConv (default: "mean").
    n_conv : int, optional
        Number of convolutional layers (default: 2).
    n_heads : int, optional
        Number of heads (for GAT) (default: 1).
    normalize : bool, optional
        Whether to normalize features (default: False).
    project : bool, optional
        Whether to project features in SAGEConv (default: False).
    aggr_sage : Union[str, List[str]], optional
        Aggregation for SAGEConv (default: ["mean"]).
    div : int, optional
        Divisor for channel splitting (default: 1).
    norm_layers : List[Tuple[str, str, str]], optional
        Edge types for which normalization is applied.
    """
    def __init__(
        self,
        hidden_channels: int,
        out_channels: int,
        dropout: float,
        layer: str,
        edge_types: List[Tuple[str, str, str]],
        aggr: str = "mean",
        n_conv: int = 2,
        n_heads: int = 1,
        normalize: bool = False,
        project: bool = False,
        aggr_sage: Union[str, List[str]] = "mean",
        div: int = 1,
        norm_layers: List[Tuple[str, str, str]] = [('child', 'child_of', 'person'),
                                                     ('person', 'parent_of', 'child')],
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.n_conv = n_conv

        if layer == "SAGE":
            # Three-layer SAGE architecture.
            self.conv1 = HeteroConv({
                edge_type: SAGEConv((-1, -1), hidden_channels, aggr=aggr_sage,
                                     normalize=normalize, project=project)
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv2 = HeteroConv({
                edge_type: SAGEConv((-1, -1), hidden_channels, aggr=aggr_sage,
                                     normalize=normalize, project=project)
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv3 = HeteroConv({
                edge_type: SAGEConv((-1, -1), hidden_channels, aggr=aggr_sage,
                                     normalize=normalize, project=project)
                for edge_type in edge_types
            }, aggr=aggr)

        elif layer == "SAGE_mixed":
            # SAGE with mixed aggregation strategies.
            self.conv1 = HeteroConv({
                edge_type: SAGEConv(
                    (-1, -1),
                    hidden_channels,
                    aggr=['mean', 'max'] if edge_type in norm_layers else "mean",
                    normalize=edge_type in norm_layers,
                    project=project
                )
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv2 = HeteroConv({
                edge_type: SAGEConv(
                    (-1, -1),
                    hidden_channels,
                    aggr=['mean', 'max'] if edge_type in norm_layers else "mean",
                    normalize=edge_type in norm_layers,
                    project=project
                )
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv3 = HeteroConv({
                edge_type: SAGEConv(
                    (-1, -1),
                    hidden_channels,
                    aggr=['mean', 'max'] if edge_type in norm_layers else "mean",
                    normalize=edge_type in norm_layers,
                    project=project
                )
                for edge_type in edge_types
            }, aggr=aggr)

        elif layer == "GAT":
            # GAT model.
            self.conv1 = HeteroConv({
                edge_type: GATv2Conv((-1, -1), hidden_channels // n_heads // div, heads=n_heads,
                                     add_self_loops=False, dropout=dropout)
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv2 = HeteroConv({
                edge_type: GATv2Conv((-1, -1), hidden_channels // n_heads // div, heads=n_heads,
                                     add_self_loops=False, dropout=dropout)
                for edge_type in edge_types
            }, aggr=aggr)
            self.conv3 = HeteroConv({
                edge_type: GATv2Conv((-1, -1), hidden_channels // n_heads // div, heads=n_heads,
                                     add_self_loops=False, dropout=dropout)
                for edge_type in edge_types
            }, aggr=aggr)
        else:
            raise ValueError("Convolutional layer type not specified or not supported.")

        self.dropout = nn.Dropout(p=dropout)
        self.mlp = nn.Linear(hidden_channels * div, out_channels, bias=True)

    def forward(self, x_dict: Dict[str, torch.Tensor],
                edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> torch.Tensor:
        """
        Forward pass of the GNN.
        
        Parameters
        ----------
        x_dict : dict
            Dictionary of node features per node type.
        edge_index_dict : dict
            Dictionary of edge indices per edge type.
        
        Returns
        -------
        torch.Tensor
            The output features for the 'child' node type.
        """
        if edge_index_dict is None or len(edge_index_dict) == 0:
            # If there are no edges, pass features through an MLP.
            return self.mlp(list(x_dict.values())[0])
        # First convolution layer.
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = {k: self.dropout(v) for k, v in x_dict.items()}
        # Second convolution layer.
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        # Optionally apply a third convolution layer.
        if self.n_conv == 3:
            x_dict = self.conv3(x_dict, edge_index_dict)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        # Final MLP on 'child' node type.
        out = self.mlp(x_dict["child"])
        return out

# %%
# =============================================================================
# Section 4: Training, Validation, and Testing Functions
# =============================================================================
def train(
    data: Dict[str, Any],
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_dict: Dict[str, torch.Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    epochs: int = 20,
) -> None:
    """
    Train the GNN model.
    
    Parameters
    ----------
    data : dict
        Hetero data object containing masks and target labels.
    model : nn.Module
        The GNN model.
    criterion : nn.Module
        Loss function.
    optimizer : torch.optim.Optimizer
        Optimizer.
    x_dict : dict
        Dictionary of node features.
    edge_index_dict : dict
        Dictionary of edge indices.
    epochs : int, optional
        Number of epochs to train (default: 20).
    """
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(x_dict, edge_index_dict)
        train_output = output[data["child"].train_mask]
        train_labels = data["child"].y[data["child"].train_mask]
        loss = criterion(train_output.squeeze(-1), train_labels.float())
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}", end=", ")
        # Optionally call validation:
        # validate(data, model, x_dict, edge_index_dict, criterion)


def validate(
    data: Dict[str, Any],
    model: nn.Module,
    x_dict: Dict[str, torch.Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    criterion: nn.Module,
) -> float:
    """
    Validate the model on the test mask.
    
    Parameters
    ----------
    data : dict
        Hetero data object.
    model : nn.Module
        The GNN model.
    x_dict : dict
        Dictionary of node features.
    edge_index_dict : dict
        Dictionary of edge indices.
    criterion : nn.Module
        Loss function.
    
    Returns
    -------
    float
        The loss on the test set.
    """
    model.eval()
    with torch.no_grad():
        output = model(x_dict, edge_index_dict)
        test_output = output[data["child"].test_mask]
        test_labels = data["child"].y[data["child"].test_mask]
        probs = torch.sigmoid(test_output.squeeze(-1))
        auc = roc_auc_score(test_labels.cpu().numpy(), probs.cpu().detach().numpy())
        loss = criterion(test_output.squeeze(-1), test_labels.float())
        print(f"Validation AUC: {auc:.4f}. Loss: {loss:.4f}")
    return loss.item()


def test(
    data: Dict[str, Any],
    model: nn.Module,
    x_dict: Dict[str, torch.Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    criterion: nn.Module,
    path_results: Optional[str] = None,
    print_classification_report: bool = False,
) -> float:
    """
    Test the model on the final test set and optionally save the results.
    
    Parameters
    ----------
    data : dict
        Hetero data object.
    model : nn.Module
        The GNN model.
    x_dict : dict
        Dictionary of node features.
    edge_index_dict : dict
        Dictionary of edge indices.
    criterion : nn.Module
        Loss function.
    path_results : str, optional
        Path to save results.
    print_classification_report : bool, optional
        Whether to print the classification report.
    
    Returns
    -------
    float
        The test loss.
    """
    model.eval()
    with torch.no_grad():
        output = model(x_dict, edge_index_dict)
        test_output = output[data["child"].final_test_mask]
        test_labels = data["child"].y[data["child"].final_test_mask]
        probs = torch.sigmoid(test_output.squeeze(-1))
        predictions = (probs > 0.5).long()
        results = {
            "Prob_true": probs.cpu().numpy(),
            "Prob_false": 1 - probs.cpu().numpy(),
            "Prediction": predictions.cpu().numpy(),
            "Actual": test_labels.cpu().numpy(),
        }
        if path_results is not None:
            pd.DataFrame(results).to_csv(f"../results/gnn_predictions/{path_results}.csv", index=False)
        auc = roc_auc_score(test_labels.cpu().numpy(), probs.cpu().detach().numpy())
        loss = criterion(test_output.squeeze(-1), test_labels.float())
        if print_classification_report:
            report = classification_report(
                test_labels.cpu(), predictions.cpu(),
                target_names=["Class 0", "Class 1"], digits=4
            )
            print(report)
        print(f"Test AUC: {auc:.4f}. Loss: {loss:.4f}")
    return loss.item()


def train_final_model(
    data: Dict[str, Any],
    x_dict: Dict[str, torch.Tensor],
    edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    best_params: Dict[str, Any],
    path_results: str = "temp",
    div: int = 1,
    final_train: bool = False,
) -> Tuple[float, nn.Module]:
    """
    Train the final model using specified hyperparameters.
    
    Parameters
    ----------
    data : dict
        Hetero data object.
    x_dict : dict
        Node feature dictionary.
    edge_index_dict : dict
        Edge index dictionary.
    best_params : dict
        Dictionary of hyperparameters.
    path_results : str, optional
        Path suffix for saving intermediate results.
    div : int, optional
        Divisor for channel splitting (default: 1).
    final_train : bool, optional
        If True, train on the final training mask; otherwise, use training mask for tuning.
    
    Returns
    -------
    tuple
        Minimum loss and the trained model.
    """
    # Set default hyperparameters if not provided.
    best_params.setdefault("layer", "SAGE")
    best_params.setdefault("normalize", True)
    best_params.setdefault("norm_layers", [('child', 'child_of', 'person'), ('person', 'parent_of', 'child')])
    best_params.setdefault("n_conv", 2)
    best_params.setdefault("aggr_sage", "mean")
    
    print("Training with hyperparameters:", best_params)
    model = HeteroGNN(
        hidden_channels=best_params["hidden_dim"],
        out_channels=1,
        dropout=best_params["dropout"],
        layer=best_params["layer"],
        aggr=best_params["aggr"],
        n_conv=best_params["n_conv"],
        n_heads=1,
        edge_types=list(edge_index_dict.keys()),
        normalize=best_params["normalize"],
        project=False,
        aggr_sage=best_params["aggr_sage"],
        norm_layers=best_params["norm_layers"],
        div=div,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])
    criterion = nn.BCEWithLogitsLoss(reduction="mean")
    min_loss = float("inf")
    epochs = best_params["epochs"]

    # Training loop.
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(x_dict, edge_index_dict)
        if final_train:
            mask = data["child"].final_train_mask
        else:
            mask = data["child"].train_mask
        train_output = output[mask]
        train_labels = data["child"].y[mask]
        loss = criterion(train_output.squeeze(-1), train_labels.float())
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}", end="; ")
        if (epoch + 1) % 10 == 0:
            val_loss = validate(data, model, x_dict, edge_index_dict, criterion)
            if val_loss < min_loss:
                min_loss = val_loss
    if final_train:
        min_loss = test(
            data, model, x_dict, edge_index_dict, criterion,
            print_classification_report=True, path_results=path_results + f"_epoch={epochs}"
        )
    return min_loss, model

# %%
# =============================================================================
# Section 5: Layer 1 – Nuclear Family Training
# =============================================================================
# For nuclear family, use the first 9 features of the 'child' node.
print("Nuclear family features:", cols_keep[:9])
x_dict = {
    "child": data["child"].x[:, :9],
    "person": data["person"].x,
}
edge_index_dict = {
    ("child", "child_of", "person"): data["child", "child_of", "person"].edge_index,
    ("person", "parent_of", "child"): data["person", "parent_of", "child"].edge_index,
}
# Define the Optuna objective for nuclear family.
def objective(trial: optuna.Trial, data: Dict[str, Any],
              x_dict: Dict[str, torch.Tensor],
              edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> float:
    hidden_dim = trial.suggest_int("hidden_dim", 16, 65, step=16)
    dropout = trial.suggest_float("dropout", 0.1, 0.3)
    lr = trial.suggest_float("lr", 0.01, 0.1, log=True)
    aggr = trial.suggest_categorical("aggr", ["mean", "cat"])
    layer = trial.suggest_categorical("layer", ["SAGE", "SAGE_mixed"])
    n_conv = trial.suggest_categorical("n_conv", [2, 3])
    normalize = trial.suggest_categorical("normalize", [False, True])
    aggr_sage = trial.suggest_categorical("aggr_sage", ["mean", "max", "sum", ("mean", "max"), ("min", "max", "mean")])
    epochs = 150  # fixed budget

    best_params = {
        "aggr": aggr,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "normalize": True,  # override to True
        "aggr_sage": aggr_sage,
        "epochs": epochs,
        "layer": "SAGE",
        "n_conv": n_conv,
    }
    return train_final_model(data, x_dict, edge_index_dict, best_params, div=1, final_train=False)[0]

study = optuna.create_study(direction="minimize")
study.optimize(lambda trial: objective(trial, data, x_dict, edge_index_dict), n_trials=40)
joblib.dump(study, "study_full_nuclear.pkl")
print("Best params (nuclear):", study.best_params)
print("Best value:", study.best_value)
for viz_func in [plot_optimization_history, plot_parallel_coordinate, plot_contour,
                 plot_param_importances, plot_slice, plot_edf]:
    fig = viz_func(study)
    fig.write_image(f"{f.path_results}/hyperparameter_optuna/gnn2_nuclear_{viz_func.__name__}.png")
    fig.show()

# %%
# Train final nuclear model with best parameters.
best_params_nuclear = {
    "aggr": "cat",
    "hidden_dim": 64,
    "dropout": 0.2,
    "lr": 0.01,
    "aggr_sage": ["mean", "max"],
    "epochs": 250,
    "layer": "SAGE",
    "normalize": True,
    "n_conv": 2,
}
path_results = "gnn_nuclear"
loss, nuclear_model = train_final_model(data, x_dict, edge_index_dict, best_params_nuclear, path_results, div=1, final_train=True)
emb_nuclear = get_embeddings(nuclear_model, x_dict, edge_index_dict)
joblib.dump(emb_nuclear, "../data_final/emb_nuclear.joblib")

# %%
# =============================================================================
# Section 6: Layer 2 – School-Level Training
# =============================================================================
# Define x_dict and edge_index_dict for school-level graph.
x_dict = {
    "child": data["child"].x,
    "person": data["person"].x,
}
edge_index_dict = {
    ("child", "school", "child"): data["child", "school", "child"].edge_index,
    ("child", "child_of", "person"): data["child", "child_of", "person"].edge_index,
    ("person", "parent_of", "child"): data["person", "parent_of", "child"].edge_index,
    ("person", "parent_or_child", "person"): data["person", "parent_or_child", "person"].edge_index,
}
# Define and run Optuna objective for school-level.
def objective_school(trial: optuna.Trial, data: Dict[str, Any],
                     x_dict: Dict[str, torch.Tensor],
                     edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> float:
    hidden_dim = trial.suggest_int("hidden_dim", 16, 65, step=16)
    dropout = trial.suggest_float("dropout", 0.1, 0.3)
    lr = trial.suggest_float("lr", 0.01, 0.1, log=True)
    aggr = trial.suggest_categorical("aggr", ["mean", "cat"])
    n_conv = trial.suggest_categorical("n_conv", [2, 3])
    normalize = trial.suggest_categorical("normalize", [False, True])
    aggr_sage = trial.suggest_categorical("aggr_sage", ["mean", "max", "sum", ("mean", "max"), ("min", "max", "mean")])
    # Try different combinations of edge types for normalization.
    combinations_normed = [
        edge_combo for i in range(1 + len(edge_index_dict.keys()))
        for edge_combo in list(combinations(edge_index_dict.keys(), i))
    ]
    norm_layers_idx = trial.suggest_int("norm_layers", 0, len(combinations_normed) - 1)
    norm_layers = combinations_normed[norm_layers_idx]
    epochs = 150

    best_params = {
        "aggr": aggr,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "normalize": normalize,
        "aggr_sage": aggr_sage,
        "epochs": epochs,
        "layer": "SAGE_mixed",
        "n_conv": n_conv,
        "norm_layers": norm_layers,
    }
    return train_final_model(data, x_dict, edge_index_dict, best_params, div=2 if aggr == "cat" else 1, final_train=False)[0]

study_school = optuna.create_study(direction="minimize")
study_school.optimize(lambda trial: objective_school(trial, data, x_dict, edge_index_dict), n_trials=40)
joblib.dump(study_school, "study_full_school.pkl")
print("Best params (school):", study_school.best_params)
print("Best value:", study_school.best_value)
for viz_func in [plot_optimization_history, plot_parallel_coordinate, plot_contour,
                 plot_param_importances, plot_slice, plot_edf]:
    fig = viz_func(study_school)
    fig.write_image(f"{f.path_results}/hyperparameter_optuna/gnn2_school_{viz_func.__name__}.png")
    fig.show()

# Train final school-level model.
best_params_school = {
    "layer": "SAGE_mixed",
    "aggr": "mean",
    "hidden_dim": 32,
    "dropout": 0.2,
    "aggr_sage": "mixed",
    "lr": 0.01,
    "epochs": 150,
    "norm_layers": [('child', 'child_of', 'person'), ('person', 'parent_of', 'child')],
    "n_conv": 2,
    "normalize": True,
}
path_results = "gnn_school_mean"
loss, school_model = train_final_model(data, x_dict, edge_index_dict, best_params_school, path_results, div=1, final_train=True)
emb_school = get_embeddings(school_model, x_dict, edge_index_dict)
joblib.dump(emb_school, "../data_final/emb_school_mean.joblib")

# Another configuration example for school-level.
best_params_school_cat = {
    "layer": "SAGE_mixed",
    "aggr": "cat",
    "hidden_dim": 32,
    "dropout": 0.2,
    "lr": 0.01,
    "aggr_sage": "mixed",
    "epochs": 150,
    "norm_layers": [('child', 'child_of', 'person'), ('person', 'parent_of', 'child')],
    "n_conv": 2,
    "normalize": True,
}
path_results = "gnn_school_cat"
loss, school_model_cat = train_final_model(data, x_dict, edge_index_dict, best_params_school_cat, path_results, div=2, final_train=True)
emb_school_cat = get_embeddings(school_model_cat, x_dict, edge_index_dict)
joblib.dump(emb_school_cat, "../data_final/emb_school_cat.joblib")

# %%
# =============================================================================
# Section 7: Layer 3 – Neighbors Model Training
# =============================================================================
x_dict = {
    "child": data["child"].x,
    "person": data["person"].x,
}
edge_index_dict = {
    ("child", "school", "child"): data["child", "school", "child"].edge_index,
    ("child", "child_of", "person"): data["child", "child_of", "person"].edge_index,
    ("person", "parent_of", "child"): data["person", "parent_of", "child"].edge_index,
    ("person", "parent_or_child", "person"): data["person", "parent_or_child", "person"].edge_index,
    ("person", "neig", "person"): data["person", "neig", "person"].edge_index,
}

def objective_neig(trial: optuna.Trial, data: Dict[str, Any],
                   x_dict: Dict[str, torch.Tensor],
                   edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> float:
    hidden_dim = trial.suggest_int("hidden_dim", 16, 65, step=16)
    dropout = trial.suggest_float("dropout", 0.1, 0.3)
    lr = trial.suggest_float("lr", 0.01, 0.1, log=True)
    aggr = trial.suggest_categorical("aggr", ["mean", "cat"])
    combinations_normed = [
        combo for i in range(1 + len(edge_index_dict.keys()))
        for combo in list(combinations(edge_index_dict.keys(), i))
    ]
    norm_layers_idx = trial.suggest_int("norm_layers", 0, len(combinations_normed) - 1)
    norm_layers = combinations_normed[norm_layers_idx]
    epochs = 150

    best_params = {
        "aggr": aggr,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "epochs": epochs,
        "layer": "SAGE_mixed",
        "n_conv": 2,
        "norm_layers": norm_layers,
    }
    return train_final_model(data, x_dict, edge_index_dict, best_params, div=2 if aggr == "cat" else 1, final_train=False)[0]

study_neig = optuna.create_study(direction="minimize")
study_neig.optimize(lambda trial: objective_neig(trial, data, x_dict, edge_index_dict), n_trials=40)
joblib.dump(study_neig, "study_full_neig.pkl")
print("Best params (neig):", study_neig.best_params)
print("Best value:", study_neig.best_value)
for viz_func in [plot_optimization_history, plot_parallel_coordinate, plot_contour,
                 plot_param_importances, plot_slice, plot_edf]:
    fig = viz_func(study_neig)
    fig.write_image(f"{f.path_results}/hyperparameter_optuna/gnn2_neig_{viz_func.__name__}.png")
    fig.show()

# %%
# Train final neighbors model.
best_params_neig = {
    "aggr": "cat",
    "hidden_dim": 16,
    "dropout": 0.1,
    "lr": 0.02,
    "epochs": 200,
    "aggr_sage": "mixed",
    "layer": "SAGE_mixed",
    "norm_layers": [
        ('person', 'parent_of', 'child'),
        ('child', 'child_of', 'person'),
        ('person', 'parent_or_child', 'person'),
        ('person', 'neig', 'person'),
    ],
    "n_conv": 2,
}
path_results = "gnn_neig"
score, neig_model = train_final_model(data, x_dict, edge_index_dict, best_params_neig, path_results, div=2, final_train=True)
emb_neig = get_embeddings(neig_model, x_dict, edge_index_dict)
joblib.dump(emb_neig, "../data_final/emb_neig.joblib")
