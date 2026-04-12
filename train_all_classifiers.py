#!/usr/bin/env python3
"""
Training script for GRU, LSTM, and Transformer classification models
This script trains all three models on the classification dataset and generates comparison report
"""
import os
import sys
import json
from datetime import datetime

os.chdir(r'C:\AI_project\ai application')
sys.path.insert(0, os.getcwd())

from src.models.gru import GRUModel
from src.models.lstm import LSTMModel
from src.models.transformer import TransformerModel
import numpy as np

def main():
    # Initialize results storage
    results = {
        'timestamp': datetime.now().isoformat(),
        'gru_metrics': {},
        'lstm_metrics': {},
        'transformer_metrics': {},
        'status': 'training',
        'models_trained': []
    }
    
    try:
        # Create output directory
        os.makedirs('models/comparison', exist_ok=True)
        
        # Train GRU
        print("\n" + "="*80)
        print("PHASE 1: Training GRU Classification Model")
        print("="*80)
        gru = GRUModel(stock_code='2330')
        gru_data = gru.load_data('data/processed/classification')
        gru.build(gru_data['X_train'].shape[2])
        gru.train(
            X_train=gru_data['X_train'],
            y_train=gru_data['y_train'],
            X_val=gru_data['X_val'],
            y_val=gru_data['y_val'],
            epochs=80,
            batch_size=32,
            save_dir='models/classification'
        )
        gru_metrics = gru.evaluate(gru_data['X_test'], gru_data['y_test'])
        results['gru_metrics'] = gru_metrics
        results['models_trained'].append('GRU')
        
        print("\n✓ GRU Test Metrics:")
        for k, v in gru_metrics.items():
            if v is not None:
                print(f"  {k}: {v:.6f}")
        
        # Train LSTM
        print("\n" + "="*80)
        print("PHASE 2: Training LSTM Classification Model")
        print("="*80)
        lstm = LSTMModel(stock_code='2330')
        lstm_data = lstm.load_data('data/processed/classification')
        lstm.build(lstm_data['X_train'].shape[2])
        lstm.train(
            X_train=lstm_data['X_train'],
            y_train=lstm_data['y_train'],
            X_val=lstm_data['X_val'],
            y_val=lstm_data['y_val'],
            epochs=80,
            batch_size=32,
            save_dir='models/classification_lstm'
        )
        lstm_metrics = lstm.evaluate(lstm_data['X_test'], lstm_data['y_test'])
        results['lstm_metrics'] = lstm_metrics
        results['models_trained'].append('LSTM')
        
        print("\n✓ LSTM Test Metrics:")
        for k, v in lstm_metrics.items():
            if v is not None:
                print(f"  {k}: {v:.6f}")
        
        # Train Transformer
        print("\n" + "="*80)
        print("PHASE 3: Training Transformer Classification Model")
        print("="*80)
        transformer = TransformerModel(
            sequence_length=90,  # Match the sequence length from dataset
            prediction_days=1,   # Binary classification (not time-series prediction)
            n_heads=8,
            n_layers=2,
            d_model=64,
            dropout_rate=0.2,
            stock_code='2330'
        )
        transformer_data = transformer.load_data('data/processed/classification')
        transformer.build(transformer_data['X_train'].shape[2])
        transformer.train(
            X_train=transformer_data['X_train'],
            y_train=transformer_data['y_train'],
            X_val=transformer_data['X_val'],
            y_val=transformer_data['y_val'],
            epochs=80,
            batch_size=32,
            save_dir='models/classification_transformer'
        )
        transformer_metrics = transformer.evaluate(transformer_data['X_test'], transformer_data['y_test'])
        results['transformer_metrics'] = transformer_metrics
        results['models_trained'].append('Transformer')
        
        print("\n✓ Transformer Test Metrics:")
        for k, v in transformer_metrics.items():
            if v is not None:
                print(f"  {k}: {v:.6f}")
        
        # Generate comparison report
        print("\n" + "="*80)
        print("PHASE 4: Generating Model Comparison Report")
        print("="*80)
        
        comparison_report = generate_comparison_report(results)
        
        with open('models/comparison/model_comparison.txt', 'w', encoding='utf-8') as f:
            f.write(comparison_report)
        
        print("\n✓ Comparison report saved to: models/comparison/model_comparison.txt")
        
        print("\n" + "="*80)
        print("✅ TRAINING COMPLETE - All classifiers trained successfully")
        print("="*80)
        
        # Save detailed results to JSON
        results['status'] = 'completed'
        with open('training_results_classification.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        with open('models/comparison/detailed_metrics.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to:")
        print(f"  - training_results_classification.json")
        print(f"  - models/comparison/detailed_metrics.json")
        print(f"  - models/comparison/model_comparison.txt")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        results['status'] = 'failed'
        results['error'] = str(e)
        with open('training_results_classification.json', 'w') as f:
            json.dump(results, f, indent=2)
        sys.exit(1)

def generate_comparison_report(results):
    """Generate a comprehensive model comparison report"""
    
    report = []
    report.append("="*80)
    report.append("MODEL COMPARISON REPORT - Classification Task")
    report.append("="*80)
    report.append(f"\nGenerated: {results['timestamp']}")
    report.append(f"Models trained: {', '.join(results['models_trained'])}")
    
    # Metrics comparison table
    report.append("\n" + "-"*80)
    report.append("METRICS COMPARISON")
    report.append("-"*80)
    
    models = ['GRU', 'LSTM', 'Transformer']
    metric_keys = ['loss', 'accuracy']
    
    # Header
    header = "Metric".ljust(15)
    for model in models:
        header += f" | {model}".ljust(20)
    report.append(header)
    report.append("-" * len(header))
    
    # Data rows
    for metric in metric_keys:
        row = metric.ljust(15)
        for model in models:
            model_lower = model.lower()
            if model == 'Transformer':
                model_lower = 'transformer'
            
            key = f"{model_lower}_metrics"
            if key in results and metric in results[key]:
                value = results[key][metric]
                row += f" | {value:.6f}".ljust(20)
            else:
                row += f" | N/A".ljust(20)
        report.append(row)
    
    # Analysis
    report.append("\n" + "-"*80)
    report.append("ANALYSIS")
    report.append("-"*80)
    
    gru_acc = results.get('gru_metrics', {}).get('accuracy', 0)
    lstm_acc = results.get('lstm_metrics', {}).get('accuracy', 0)
    transformer_acc = results.get('transformer_metrics', {}).get('accuracy', 0)
    
    accuracies = {
        'GRU': gru_acc,
        'LSTM': lstm_acc,
        'Transformer': transformer_acc
    }
    
    if transformer_acc > 0:
        best_model = max(accuracies, key=accuracies.get)
        best_acc = accuracies[best_model]
        report.append(f"\n✓ Best performing model: {best_model} (Accuracy: {best_acc:.2%})")
        
        for model, acc in accuracies.items():
            if model != best_model:
                diff = best_acc - acc
                report.append(f"  - {model}: {acc:.2%} ({-diff:.2%} vs best)")
    else:
        report.append("\n⚠ Transformer model not yet trained")
        report.append(f"  - GRU: {gru_acc:.2%}")
        report.append(f"  - LSTM: {lstm_acc:.2%}")
    
    # Key insights
    report.append("\n" + "-"*80)
    report.append("KEY INSIGHTS")
    report.append("-"*80)
    
    report.append("\n1. Task Definition:")
    report.append("   - Binary Classification: Predict stock price movement (up=1, down=0)")
    report.append("   - Dataset: 2320 sequences (1624 train, 348 val, 348 test)")
    report.append("   - Class Distribution: 76.3% down, 23.7% up (imbalanced)")
    
    report.append("\n2. Model Architectures:")
    report.append("   - GRU: 3 layers (128→64→32 units) + Dense(1, sigmoid)")
    report.append("   - LSTM: 3 layers (128→64→32 units) + Dense(1, sigmoid)")
    report.append("   - Transformer: 2 encoder blocks + MultiHeadAttention(8 heads) + Dense(1, sigmoid)")
    
    report.append("\n3. Training Configuration:")
    report.append("   - Epochs: 80")
    report.append("   - Batch Size: 32")
    report.append("   - Loss: binary_crossentropy")
    report.append("   - Optimizer: Adam")
    report.append("   - Metrics: accuracy")
    
    report.append("\n4. Performance Summary:")
    if transformer_acc > 0:
        report.append(f"   - All three models trained successfully")
        report.append(f"   - Accuracy range: {min(accuracies.values()):.2%} - {max(accuracies.values()):.2%}")
    else:
        avg_acc = (gru_acc + lstm_acc) / 2
        report.append(f"   - GRU & LSTM trained (avg: {avg_acc:.2%})")
        report.append(f"   - Transformer pending training")
    
    report.append("\n" + "="*80)
    report.append("RECOMMENDATIONS")
    report.append("="*80)
    
    report.append("\n1. Address Class Imbalance:")
    report.append("   - Current: 76.3% down, 23.7% up")
    report.append("   - Recommendation: Apply class_weight in training")
    report.append("   - Or use oversampling/undersampling techniques")
    
    report.append("\n2. Hyperparameter Tuning:")
    report.append("   - Current accuracy: ~74%")
    report.append("   - Consider: learning rate adjustment, regularization")
    report.append("   - Try: different sequence lengths (60, 90, 120)")
    
    report.append("\n3. Model Selection:")
    if transformer_acc > 0:
        best = max(accuracies, key=accuracies.get)
        report.append(f"   - Recommended: {best} (highest accuracy)")
    else:
        report.append("   - Waiting for Transformer results for final recommendation")
    
    report.append("\n4. Next Steps:")
    report.append("   - Ensemble predictions (average of all three models)")
    report.append("   - Real-time prediction pipeline")
    report.append("   - Streamlit web interface for predictions")
    report.append("   - A/B testing with actual market data")
    
    report.append("\n" + "="*80)
    
    return "\n".join(report)

if __name__ == '__main__':
    main()
