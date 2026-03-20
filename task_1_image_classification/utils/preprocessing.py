def preprocess_mnist_from_df(train_df, test_df):
    '''
    Split MNIST data into features and labels, normalize pixel values,
    and prepare two input formats:
    - flattened input for Random Forest and Feed-Forward NN
    - image-shaped input for CNN
    '''
    # split
    X_train = train_df.drop(columns=['label']).values
    y_train = train_df['label'].values

    X_test = test_df.drop(columns=['label']).values
    y_test = test_df['label'].values

    # normalize
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0

    # flat (rf, nn)
    X_train_flat = X_train
    X_test_flat = X_test

    # cnn
    X_train_cnn = X_train.reshape(-1, 28, 28, 1)
    X_test_cnn = X_test.reshape(-1, 28, 28, 1)

    return {
        'X_train_flat': X_train_flat,
        'X_test_flat': X_test_flat,
        'X_train_cnn': X_train_cnn,
        'X_test_cnn': X_test_cnn,
        'y_train': y_train,
        'y_test': y_test,
    }


def get_model_paths(models_dir):
    return {
        'rf': models_dir / 'rf_model.pkl',
        'nn': models_dir / 'nn_model.keras',
        'cnn': models_dir / 'cnn_model.keras',
    }


def get_model_kwargs(algorithm):
    if algorithm == 'rf':
        return {'n_estimators': 100, 'random_state': 42}
    if algorithm == 'nn':
        return {'epochs': 10, 'batch_size': 128, 'activation': 'relu'}
    if algorithm == 'cnn':
        return {'epochs': 10, 'batch_size': 128, 'activation': 'relu'}
    raise ValueError("algorithm must be one of: 'rf', 'nn', 'cnn'")
