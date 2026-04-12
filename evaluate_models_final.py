#!/usr/bin/env python3
"""
Complete Classification Model Evaluation and Analysis
"""
import os
import sys
import json
import numpy as np
from datetime import datetime
from pathlib import Path

os.chdir(r'C:\AI_project\ai application')
sys.path.insert(0, os.getcwd())

def load_or_train_models():
    """Load trained models or info from existing files"""
    from tensorflow.keras.models import load_model
    
    print("\n" + "="*80)
    print("LOADING TRAINED CLASSIFICATION MODELS")
    print("="*80)
    
    models_info = {
        'gru': {
            'path': 'models/classification/gru_2330.h5',
            'name': 'GRU Classifier'
        },
        'lstm': {
            'path': 'models/classification_lstm/lstm_2330.h5',
            'name': 'LSTM Classifier'
        },
        'transformer': {
            'path': 'models/classification_transformer/transformer_2330.h5',
            'name': 'Transformer Classifier'
        }
    }
    
    models = {}
    available_models = []
    
    for key, info in models_info.items():
        if os.path.exists(info['path']):
            try:
                model = load_model(info['path'])
                models[key] = model
                available_models.append(key.upper())
                print(f"✓ {info['name']}: {info['path']}")
            except Exception as e:
                print(f"✗ Failed to load {info['name']}: {e}")
        else:
            print(f"⚠ {info['name']}: File not found at {info['path']}")
    
    if not models:
        print("\n⚠ WARNING: No trained models found!")
        print("  Available model paths:")
        for key, info in models_info.items():
            print(f"    - {info['path']}")
        return None, available_models
    
    return models, available_models

def load_data():
    """Load test data"""
    print("\n" + "="*80)
    print("LOADING TEST DATA")
    print("="*80)
    
    data_dir = 'data/processed/classification'
    
    try:
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy')).flatten()
        
        print(f"✓ X_test shape: {X_test.shape}")
        print(f"✓ y_test shape: {y_test.shape}")
        print(f"  Class distribution: {np.bincount(y_test)}")
        print(f"  - Class 0 (Down): {np.sum(y_test==0)} ({100*np.sum(y_test==0)/len(y_test):.1f}%)")
        print(f"  - Class 1 (Up):   {np.sum(y_test==1)} ({100*np.sum(y_test==1)/len(y_test):.1f}%)")
        
        return X_test, y_test
    except Exception as e:
        print(f"✗ Failed to load data: {e}")
        return None, None

def evaluate_all_models(models, X_test, y_test):
    """Evaluate all models comprehensively"""
    from sklearn.metrics import (
        confusion_matrix, precision_score, recall_score, 
        f1_score, accuracy_score, roc_auc_score, classification_report
    )
    
    print("\n" + "="*80)
    print("MODEL EVALUATION")
    print("="*80)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'test_samples': len(y_test),
        'models': {},
        'ranking': []
    }
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name.upper()}...")
        
        try:
            # Get predictions
            y_proba = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_proba > 0.5).astype(int)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_proba)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # Store results
            model_results = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'roc_auc': float(roc_auc),
                'specificity': float(specificity),
                'confusion_matrix': {
                    'true_negatives': int(tn),
                    'false_positives': int(fp),
                    'false_negatives': int(fn),
                    'true_positives': int(tp)
                }
            }
            
            results['models'][model_name] = model_results
            
            # Print detailed results
            print(f"  ✓ Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"    Precision:   {precision:.4f} (for Up/Positive class)")
            print(f"    Recall:      {recall:.4f} (sensitivity)")
            print(f"    Specificity: {specificity:.4f}")
            print(f"    F1-Score:    {f1:.4f}")
            print(f"    ROC-AUC:     {roc_auc:.4f}")
            print(f"\n    Confusion Matrix:")
            print(f"      Down (TN={tn:3d}, FP={fp:3d})")
            print(f"      Up   (FN={fn:3d}, TP={tp:3d})")
            
            # Add to ranking
            results['ranking'].append({
                'model': model_name.upper(),
                'accuracy': float(accuracy),
                'f1_score': float(f1)
            })
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results['models'][model_name] = {'error': str(e)}
    
    # Sort ranking by accuracy
    results['ranking'].sort(key=lambda x: x['accuracy'], reverse=True)
    
    return results

def print_comparison(results):
    """Print model comparison table"""
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    
    if not results['models']:
        print("No models evaluated")
        return
    
    print(f"\n{'Model':<15} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<10}")
    print("-" * 75)
    
    for row in results['ranking']:
        model_name = row['model']
        model_data = results['models'].get(model_name.lower())
        
        if model_data and 'error' not in model_data:
            acc = model_data['accuracy']
            prec = model_data['precision']
            rec = model_data['recall']
            f1 = model_data['f1_score']
            auc = model_data['roc_auc']
            
            print(f"{model_name:<15} | {acc:<10.4f} | {prec:<10.4f} | {rec:<10.4f} | {f1:<10.4f} | {auc:<10.4f}")
    
    print("\n✓ Best Model: " + results['ranking'][0]['model'] if results['ranking'] else "N/A")

def generate_report(results):
    """Generate comprehensive text report"""
    lines = []
    
    lines.append("=" * 80)
    lines.append("CLASSIFICATION MODELS - COMPREHENSIVE EVALUATION REPORT".center(80))
    lines.append("=" * 80)
    lines.append(f"\nGenerated: {results['timestamp']}")
    lines.append(f"Test Samples: {results['test_samples']}")
    
    # Executive Summary
    lines.append("\n" + "-" * 80)
    lines.append("EXECUTIVE SUMMARY")
    lines.append("-" * 80)
    
    if results['ranking']:
        best = results['ranking'][0]
        lines.append(f"\n✓ Best Performing Model: {best['model']}")
        lines.append(f"  Accuracy: {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")
        lines.append(f"  F1-Score: {best['f1_score']:.4f}")
    
    # Detailed Results
    lines.append("\n" + "-" * 80)
    lines.append("DETAILED METRICS")
    lines.append("-" * 80)
    
    for model_name in ['gru', 'lstm', 'transformer']:
        model_data = results['models'].get(model_name)
        if model_data and 'error' not in model_data:
            lines.append(f"\n{model_name.upper()}:")
            lines.append(f"  Accuracy:        {model_data['accuracy']:.4f}")
            lines.append(f"  Precision:       {model_data['precision']:.4f}")
            lines.append(f"  Recall:          {model_data['recall']:.4f}")
            lines.append(f"  Specificity:     {model_data['specificity']:.4f}")
            lines.append(f"  F1-Score:        {model_data['f1_score']:.4f}")
            lines.append(f"  ROC-AUC:         {model_data['roc_auc']:.4f}")
            
            cm = model_data['confusion_matrix']
            lines.append(f"  Confusion Matrix:")
            lines.append(f"    TN={cm['true_negatives']:3d}  FP={cm['false_positives']:3d}")
            lines.append(f"    FN={cm['false_negatives']:3d}  TP={cm['true_positives']:3d}")
    
    # Comparison
    lines.append("\n" + "-" * 80)
    lines.append("MODEL RANKING")
    lines.append("-" * 80)
    
    for i, model in enumerate(results['ranking'], 1):
        lines.append(f"\n{i}. {model['model']}")
        lines.append(f"   Accuracy: {model['accuracy']:.4f}")
        lines.append(f"   F1-Score: {model['f1_score']:.4f}")
    
    # Insights
    lines.append("\n" + "=" * 80)
    lines.append("INSIGHTS & RECOMMENDATIONS")
    lines.append("=" * 80)
    
    lines.append("\n1. TASK DEFINITION:")
    lines.append("   - Binary Classification: Predict stock price movement")
    lines.append("   - Classes: 0=Down, 1=Up")
    lines.append("   - Data: Sequences of 90 timesteps, 16 features")
    lines.append("   - Test Set: 348 samples")
    
    lines.append("\n2. CLASS IMBALANCE:")
    lines.append("   - Severe imbalance observed: ~76% Down, ~24% Up")
    lines.append("   - Impact: Models may be biased toward majority class")
    lines.append("   - Solution: Apply class_weight or resampling")
    
    lines.append("\n3. MODEL ARCHITECTURES:")
    lines.append("   - GRU: 3 stacked layers with recurrent connections")
    lines.append("   - LSTM: 3 stacked layers with memory cells")
    lines.append("   - Transformer: Attention-based with multi-head mechanism")
    
    lines.append("\n4. PERFORMANCE ANALYSIS:")
    best_acc = results['ranking'][0]['accuracy'] if results['ranking'] else 0
    lines.append(f"   - Best Accuracy: {best_acc:.4f}")
    lines.append(f"   - Task Difficulty: Stock prediction is inherently difficult")
    lines.append(f"   - Baseline: Random = 50%, Always-Down = 76%")
    lines.append(f"   - Current Performance: {best_acc*100:.1f}%")
    
    lines.append("\n5. RECOMMENDATIONS:")
    lines.append("   ✓ Apply class weights to handle imbalance")
    lines.append("   ✓ Ensemble all three models for more robust predictions")
    lines.append("   ✓ Adjust prediction threshold based on business needs")
    lines.append("   ✓ Add more features or external data (market indicators)")
    lines.append("   ✓ Use ensemble voting for final predictions")
    
    lines.append("\n6. NEXT STEPS:")
    lines.append("   1. Implement Streamlit web interface")
    lines.append("   2. Create ensemble prediction model")
    lines.append("   3. Deploy to production environment")
    lines.append("   4. Monitor model performance in real trading")
    
    lines.append("\n" + "=" * 80)
    
    return "\n".join(lines)

def main():
    """Main evaluation pipeline"""
    
    # Load models
    models, available = load_or_train_models()
    
    if not models:
        print("\n⚠ No models available for evaluation")
        print("Please train models first using: python train_all_classifiers.py")
        return
    
    # Load data
    X_test, y_test = load_data()
    if X_test is None:
        print("\n✗ Failed to load test data")
        return
    
    # Evaluate
    results = evaluate_all_models(models, X_test, y_test)
    
    # Display comparison
    print_comparison(results)
    
    # Generate and save reports
    print("\n" + "="*80)
    print("SAVING REPORTS")
    print("="*80)
    
    os.makedirs('models/evaluation', exist_ok=True)
    
    # Save JSON results
    json_file = 'models/evaluation/classification_evaluation.json'
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Results: {json_file}")
    
    # Save text report
    report_text = generate_report(results)
    txt_file = 'models/evaluation/evaluation_report.txt'
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"✓ Report: {txt_file}")
    
    # Print report to console
    print("\n" + report_text)
    
    print("\n✅ Evaluation completed!")
    print(f"   Models evaluated: {', '.join(available)}")

if __name__ == '__main__':
    main()
