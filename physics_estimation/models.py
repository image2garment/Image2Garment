"""The four regressors, each as fit_predict(X_train, y_train, X_val, y_val, X_test) -> y_test."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from tabpfn_mechanics.feature_spec import TARGET_PARAMS

RF_PARAMS = dict(n_estimators=200, max_depth=30, min_samples_split=0.0703, min_samples_leaf=0.00165,
                 max_features=0.9595, random_state=42)


def fit_predict_tabpfn(X_train, y_train, X_val, y_val, X_test, device='auto', seed=0):
    from tabpfn import TabPFNRegressor
    # TabPFN normalises internally, so features and targets stay raw
    model = MultiOutputRegressor(TabPFNRegressor(device=device, random_state=seed), n_jobs=1)
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_random_forest(X_train, y_train, X_val, y_val, X_test, **_):
    x_scaler, y_scaler = StandardScaler().fit(X_train), StandardScaler().fit(y_train)
    model = MultiOutputRegressor(RandomForestRegressor(**RF_PARAMS), n_jobs=-1)
    model.fit(x_scaler.transform(X_train), y_scaler.transform(y_train))
    return y_scaler.inverse_transform(model.predict(x_scaler.transform(X_test)))


def exponential_kernel(A, B):
    return np.exp(-euclidean_distances(A, B))


def fit_predict_svr(X_train, y_train, X_val, y_val, X_test, **_):
    """Exponential-kernel SVR; C chosen on validation MAE of warp bending stiffness."""
    x_scaler, y_scaler = StandardScaler().fit(X_train), StandardScaler().fit(y_train)
    X_train, X_val, X_test = (x_scaler.transform(X) for X in (X_train, X_val, X_test))
    y_train, y_val = y_scaler.transform(y_train), y_scaler.transform(y_val)
    target = TARGET_PARAMS.index('Bending_Warp_Stiffness_gmm2s2')
    val_mae = {C: mean_absolute_error(y_val[:, target], SVR(kernel=exponential_kernel, C=C, epsilon=0.1)
                                      .fit(X_train, y_train[:, target]).predict(X_val)) for C in (0.1, 1.0, 10.0, 100.0)}
    best_C = min(val_mae, key=val_mae.get)
    model = MultiOutputRegressor(SVR(kernel=exponential_kernel, C=best_C, epsilon=0.1), n_jobs=-1).fit(X_train, y_train)
    return y_scaler.inverse_transform(model.predict(X_test))


def fit_predict_mlp(X_train, y_train, X_val, y_val, X_test, device='auto', **_):
    """512-256-128-64 MLP with batch norm and dropout, early-stopped on validation MSE."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)
    np.random.seed(42)
    x_scaler, y_scaler = StandardScaler().fit(X_train.astype(np.float32)), StandardScaler().fit(y_train.astype(np.float32))
    to_tensor = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    X_train, X_val, X_test = (to_tensor(x_scaler.transform(X.astype(np.float32))) for X in (X_train, X_val, X_test))
    y_train, y_val = to_tensor(y_scaler.transform(y_train.astype(np.float32))), to_tensor(
        y_scaler.transform(y_val.astype(np.float32)))

    layers, in_features = [], X_train.shape[1]
    for width in (512, 256, 128, 64):
        layers += [nn.Linear(in_features, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.2)]
        in_features = width
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    net = nn.Sequential(*layers, nn.Linear(in_features, y_train.shape[1])).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5, min_lr=1e-5)
    mse_loss, best_loss, best_state, stale_epochs = nn.MSELoss(), float('inf'), None, 0
    for _epoch in range(500):
        net.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            mse_loss(net(xb.to(device)), yb.to(device)).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = mse_loss(net(X_val.to(device)), y_val.to(device)).item()
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_state, stale_epochs = val_loss, {k: v.cpu().clone() for k, v in net.state_dict().items()}, 0
        else:
            stale_epochs += 1
            if stale_epochs >= 30:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return y_scaler.inverse_transform(net(X_test.to(device)).cpu().numpy())


MODELS = {'tabpfn': fit_predict_tabpfn, 'rf': fit_predict_random_forest, 'mlp': fit_predict_mlp, 'svr': fit_predict_svr}
