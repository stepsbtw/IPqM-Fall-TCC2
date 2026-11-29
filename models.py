def build_model(args):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def overrides(**mapping):
        return {param: getattr(args, attr) for param, attr in mapping.items()
                if getattr(args, attr, None) is not None}

    if args.model == 'rf':
        return RandomForestClassifier(**overrides(n_estimators='trees', max_depth='max_depth', min_samples_leaf='min_samples_leaf', random_state='seed', n_jobs='jobs'))
    if args.model == 'linearsvc':
        return make_pipeline(StandardScaler(), LinearSVC(**overrides(C='svm_c', random_state='seed', max_iter='svm_max_iter')))
    if args.model == 'knn':
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**overrides(n_neighbors='knn_neighbors', weights='knn_weights', p='knn_p', n_jobs='jobs')))
    if args.model == 'lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**overrides(n_estimators='lgbm_n_estimators', learning_rate='lgbm_learning_rate', num_leaves='lgbm_num_leaves', max_depth='lgbm_max_depth', min_child_samples='lgbm_min_child_samples', subsample='lgbm_subsample', subsample_freq='lgbm_subsample_freq', colsample_bytree='lgbm_colsample_bytree', reg_lambda='lgbm_reg_lambda', random_state='seed', n_jobs='jobs', verbosity='lgbm_verbosity'))
    raise ValueError(f'Unknown model: {args.model}')


def build_cnn_model(in_channels, n_classes, architecture="cnn1d", window_samples=100):
    import torch
    from torch import nn
    class HAR1DCNN(nn.Module):

        def __init__(self, in_channels, n_classes):
            super().__init__()
            self.features = nn.Sequential(nn.Conv1d(in_channels, 64, kernel_size=5, padding=2), nn.ReLU(inplace=True), nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(inplace=True), nn.MaxPool1d(2), nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(inplace=True), nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(inplace=True), nn.MaxPool1d(2))
            self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, n_classes))

        def forward(self, x):
            h = self.features(x)
            return self.head(torch.cat((h.mean(dim=-1), h.amax(dim=-1)), dim=1))
    if architecture == 'cnn1d':
        return HAR1DCNN(in_channels, n_classes)

    # Adaptations of Santos et al. (2019), DOI: 10.3390/s19071644.
    # Valid temporal convolutions; logits for PyTorch CrossEntropyLoss.
    if architecture == 'cnn1conv':
        if window_samples < 6:
            raise ValueError('CNN-1Conv requires at least 6 samples')
        features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
            nn.Dropout(0.35),
        )
        length = (window_samples - 3) // 3
    elif architecture == 'cnn3b3conv':
        if window_samples < 36:
            raise ValueError('CNN-3B3Conv requires at least 36 samples')
        features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
            nn.Dropout(0.35),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
            nn.Dropout(0.35),
        )
        length = ((window_samples - 9) // 3 - 6) // 3
    else:
        raise ValueError(f'Unknown CNN architecture: {architecture}')

    return nn.Sequential(
        features,
        nn.Flatten(),
        nn.Linear(64 * length, 64),
        nn.ReLU(inplace=True),
        nn.Linear(64, 32),
        nn.ReLU(inplace=True),
        nn.Linear(32, n_classes),
    )
