from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, log_loss)
from sklearn.model_selection import (GridSearchCV, cross_val_score, learning_curve)
from sklearn.base import is_classifier
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def evaluate_model(model, X_train, y_train, X_test, y_test, cv=5,
                  verbose=True, plot_learning_curve=True, plot_residuals=True):
    """
    Comprehensive model evaluation for classification with metrics, cross-validation, and visual diagnostics.

    Parameters:
    - model: sklearn estimator or GridSearchCV/RandomSearchCV object
    - X_train, y_train: Training data
    - X_test, y_test: Test data
    - cv: Number of cross-validation folds
    - verbose: Whether to print detailed results
    - plot_learning_curve: Whether to plot learning curves
    - plot_residuals: Whether to plot confusion matrix and ROC curve (if applicable)

    Returns:
    - Dictionary containing all evaluation metrics and results
    """

    results = {}
    start_time = time.time()

    # Check if it's a classification problem
    if not is_classifier(model):
        raise ValueError("This evaluation function is for classification models only.")

    # Handle hyperparameter tuning if model is a search object
    if hasattr(model, "best_estimator_"):
        if verbose:
            print(f"⏳ Tuning hyperparameters using {model.__class__.__name__}...")

        model.fit(X_train, y_train)
        best_model = model.best_estimator_
        best_params = model.best_params_
        best_cv_score = model.best_score_

        if verbose:
            print("✅ Best parameters found:", best_params)
            print(f"🏆 Best CV accuracy during search: {best_cv_score:.4f}")
    else:
        best_model = model
        best_params = None
        best_model.fit(X_train, y_train)

    # Training and prediction timing
    predict_start = time.time()
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    y_proba_train = best_model.predict_proba(X_train)[:, 1] if hasattr(best_model, "predict_proba") else None
    y_proba_test = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None
    predict_time = time.time() - predict_start

    # Calculate metrics
    metrics = {
        'train': {
            'accuracy': accuracy_score(y_train, y_pred_train),
            'precision': precision_score(y_train, y_pred_train, average='weighted'),
            'recall': recall_score(y_train, y_pred_train, average='weighted'),
            'f1': f1_score(y_train, y_pred_train, average='weighted'),
            'log_loss': log_loss(y_train, y_proba_train) if y_proba_train is not None else None,
            'roc_auc': roc_auc_score(y_train, y_proba_train) if y_proba_train is not None else None
        },
        'test': {
            'accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test, average='weighted'),
            'recall': recall_score(y_test, y_pred_test, average='weighted'),
            'f1': f1_score(y_test, y_pred_test, average='weighted'),
            'log_loss': log_loss(y_test, y_proba_test) if y_proba_test is not None else None,
            'roc_auc': roc_auc_score(y_test, y_proba_test) if y_proba_test is not None else None
        }
    }

    # Cross-validation
    cv_results = {
        'accuracy': cross_val_score(best_model, X_train, y_train, scoring='accuracy', cv=cv),
        'f1': cross_val_score(best_model, X_train, y_train, scoring='f1_weighted', cv=cv),
        'roc_auc': cross_val_score(best_model, X_train, y_train, scoring='roc_auc', cv=cv) if hasattr(best_model, "predict_proba") else None
    }

    # Store all results
    results.update({
        'model': best_model,
        'best_params': best_params,
        'metrics': metrics,
        'cv_results': cv_results,
        'predict_time': predict_time,
        'total_time': time.time() - start_time,
        'confusion_matrix': confusion_matrix(y_test, y_pred_test),
        'classification_report': classification_report(y_test, y_pred_test, output_dict=True)
    })

    if verbose:
        # Print comprehensive results
        print(f"\n📊 FINAL EVALUATION RESULTS FOR {best_model.__class__.__name__}")
        print("="*80)

        print("\n🔧 Model Parameters:")
        print(best_model.get_params())

        print("\n📈 Performance Metrics:")
        metrics_df = pd.DataFrame({
            'Train': [f"{metrics['train']['accuracy']:.4f}",
                     f"{metrics['train']['precision']:.4f}",
                     f"{metrics['train']['recall']:.4f}",
                     f"{metrics['train']['f1']:.4f}",
                     f"{metrics['train']['log_loss']:.4f}" if metrics['train']['log_loss'] is not None else 'N/A',
                     f"{metrics['train']['roc_auc']:.4f}" if metrics['train']['roc_auc'] is not None else 'N/A'],
            'Test': [f"{metrics['test']['accuracy']:.4f}",
                    f"{metrics['test']['precision']:.4f}",
                    f"{metrics['test']['recall']:.4f}",
                    f"{metrics['test']['f1']:.4f}",
                    f"{metrics['test']['log_loss']:.4f}" if metrics['test']['log_loss'] is not None else 'N/A',
                    f"{metrics['test']['roc_auc']:.4f}" if metrics['test']['roc_auc'] is not None else 'N/A']
        }, index=['Accuracy', 'Precision', 'Recall', 'F1', 'Log Loss', 'ROC AUC'])
        print(metrics_df)

        print("\n🎯 Cross-Validation Results:")
        print(f"Mean Accuracy: {np.mean(cv_results['accuracy']):.4f} (±{np.std(cv_results['accuracy']):.4f})")
        print(f"Mean F1: {np.mean(cv_results['f1']):.4f} (±{np.std(cv_results['f1']):.4f})")
        if cv_results['roc_auc'] is not None:
            print(f"Mean ROC AUC: {np.mean(cv_results['roc_auc']):.4f} (±{np.std(cv_results['roc_auc']):.4f})")

        print("\n⏱ Performance Timing:")
        print(f"Prediction time: {predict_time:.4f}s")
        print(f"Total evaluation time: {results['total_time']:.2f}s")

        print("\n📝 Classification Report:")
        print(classification_report(y_test, y_pred_test))

    # Diagnostic plots
    if plot_learning_curve:
        plot_learning_curves(best_model, X_train, y_train, cv=cv)

    if plot_residuals:
        plot_confusion_matrix_and_roc(y_test, y_pred_test, y_proba_test)

    return results


def plot_learning_curves(model, X, y, cv=5):
    """Plot learning curves for the classification model"""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring='accuracy',
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1)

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
    plt.ylabel("Accuracy")
    plt.title("Learning Curves")
    plt.legend(loc="best")
    plt.grid()
    plt.show()


def plot_confusion_matrix_and_roc(y_true, y_pred, y_proba=None):
    """Plot confusion matrix and ROC curve for classification model"""
    plt.figure(figsize=(15, 5))
    
    # Confusion Matrix
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted 0', 'Predicted 1'], 
                yticklabels=['Actual 0', 'Actual 1'])
    plt.title('Confusion Matrix')
    
    # ROC Curve (if probabilities are available)
    if y_proba is not None:
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.subplot(1, 2, 2)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
    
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