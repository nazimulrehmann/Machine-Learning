from sklearn.metrics import (mean_squared_error, 
                            mean_absolute_error, 
                            r2_score, 
                            explained_variance_score)
from sklearn.model_selection import ( GridSearchCV, cross_val_score, learning_curve)
from sklearn.base import is_classifier

def evaluate_model(model, X_train, y_train, X_test, y_test, cv=5,
                  verbose=True, plot_learning_curve=True, plot_residuals=True):
    """
    Comprehensive model evaluation with metrics, cross-validation, and visual diagnostics.

    Parameters:
    - model: sklearn estimator or GridSearchCV/RandomSearchCV object
    - X_train, y_train: Training data
    - X_test, y_test: Test data
    - cv: Number of cross-validation folds
    - verbose: Whether to print detailed results
    - plot_learning_curve: Whether to plot learning curves
    - plot_residuals: Whether to plot residual analysis

    Returns:
    - Dictionary containing all evaluation metrics and results
    """

    results = {}
    start_time = time.time()

    # Handle hyperparameter tuning if model is a search object
    if hasattr(model, "best_estimator_"):
        if verbose:
            print(f"⏳ Tuning hyperparameters using {model.__class__.__name__}...")

        model.fit(X_train, y_train)
        best_model = model.best_estimator_
        best_params = model.best_params_
        best_cv_rmse = np.sqrt(-model.best_score_)

        if verbose:
            print("✅ Best parameters found:", best_params)
            print(f"🏆 Best CV RMSE during search: {best_cv_rmse:.4f}")
    else:
        best_model = model
        best_params = None
        best_model.fit(X_train, y_train)

    # Training and prediction timing
    predict_start = time.time()
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    predict_time = time.time() - predict_start

    # Calculate metrics
    metrics = {
        'train': {
            'mse': mean_squared_error(y_train, y_pred_train),
            'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'mae': mean_absolute_error(y_train, y_pred_train),
            'r2': r2_score(y_train, y_pred_train),
            'explained_variance': explained_variance_score(y_train, y_pred_train)
        },
        'test': {
            'mse': mean_squared_error(y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'mae': mean_absolute_error(y_test, y_pred_test),
            'r2': r2_score(y_test, y_pred_test),
            'explained_variance': explained_variance_score(y_test, y_pred_test)
        }
    }

    # Cross-validation
    cv_results = {
        'rmse': np.sqrt(-cross_val_score(best_model, X_train, y_train,
                                       scoring='neg_mean_squared_error', cv=cv)),
        'r2': cross_val_score(best_model, X_train, y_train, scoring='r2', cv=cv)
    }

    # Store all results
    results.update({
        'model': best_model,
        'best_params': best_params,
        'metrics': metrics,
        'cv_results': cv_results,
        'predict_time': predict_time,
        'total_time': time.time() - start_time
    })

    if verbose:
        # Print comprehensive results
        print(f"\n📊 FINAL EVALUATION RESULTS FOR {best_model.__class__.__name__}")
        print("="*80)

        print("\n🔧 Model Parameters:")
        print(best_model.get_params())

        print("\n📈 Performance Metrics:")
        metrics_df = pd.DataFrame({
            'Train': [f"{metrics['train']['rmse']:.4f}",
                     f"{metrics['train']['mae']:.4f}",
                     f"{metrics['train']['r2']:.4f}",
                     f"{metrics['train']['explained_variance']:.4f}"],
            'Test': [f"{metrics['test']['rmse']:.4f}",
                    f"{metrics['test']['mae']:.4f}",
                    f"{metrics['test']['r2']:.4f}",
                    f"{metrics['test']['explained_variance']:.4f}"]
        }, index=['RMSE', 'MAE', 'R²', 'Explained Variance'])
        print(metrics_df)

        print("\n🎯 Cross-Validation Results:")
        print(f"Mean RMSE: {np.mean(cv_results['rmse']):.4f} (±{np.std(cv_results['rmse']):.4f})")
        print(f"Mean R²: {np.mean(cv_results['r2']):.4f} (±{np.std(cv_results['r2']):.4f})")

        print("\n⏱ Performance Timing:")
        print(f"Prediction time: {predict_time:.4f}s")
        print(f"Total evaluation time: {results['total_time']:.2f}s")

    # Diagnostic plots
    if plot_learning_curve:
        plot_learning_curves(best_model, X_train, y_train, cv=cv)

    if plot_residuals:
        plot_residual_analysis(y_test, y_pred_test)

    return results


def plot_learning_curves(model, X, y, cv=5):
    """Plot learning curves for the model"""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring='neg_mean_squared_error',
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1)

    train_scores = np.sqrt(-train_scores)
    val_scores = np.sqrt(-val_scores)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', color="r", label="Training")
    plt.plot(train_sizes, val_scores.mean(axis=1), 'o-', color="g", label="Cross-validation")
    plt.fill_between(train_sizes,
                    train_scores.mean(axis=1) - train_scores.std(axis=1),
                    train_scores.mean(axis=1) + train_scores.std(axis=1),
                    alpha=0.1, color="r")
    plt.fill_between(train_sizes,
                    val_scores.mean(axis=1) - val_scores.std(axis=1),
                    val_scores.mean(axis=1) + val_scores.std(axis=1),
                    alpha=0.1, color="g")

    plt.xlabel("Training examples")
    plt.ylabel("RMSE")
    plt.title("Learning Curves")
    plt.legend(loc="best")
    plt.grid()
    plt.show()


def plot_residual_analysis(y_true, y_pred):
    """Plot residual analysis for regression model"""
    residuals = y_true - y_pred

    plt.figure(figsize=(15, 5))

    # Residuals vs Predicted
    plt.subplot(1, 3, 1)
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residuals vs Predicted')

    # Residual distribution
    plt.subplot(1, 3, 2)
    sns.histplot(residuals, kde=True)
    plt.xlabel('Residuals')
    plt.title('Residual Distribution')

    # Q-Q plot of residuals
    plt.subplot(1, 3, 3)
    stats.probplot(residuals, plot=plt)
    plt.title('Q-Q Plot of Residuals')

    plt.tight_layout()
    plt.show()
    # usage 
results = evaluate_model(
    lr,
    X_train=x_train,
    y_train=y_train,
    X_test=x_test,
    y_test=y_test,
    verbose=True,
    cv=5,
    plot_learning_curve=True,
    plot_residuals=True
)