"""
NEPSE Stock Price Prediction Utility
This script loads a trained Informer model and makes predictions on NEPSE data.
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import timedelta

from exp.exp_informer import Exp_Informer

class Args:
    """Arguments container for the model"""
    def __init__(self):
        # Model settings
        self.model = 'informer'
        self.data = 'NEPSE'
        self.root_path = './data/'
        self.data_path = 'nepse_processed.csv'
        self.features = 'M'  # M, S, MS
        self.target = 'close'
        self.freq = 'd'
        self.checkpoints = './checkpoints/'
        
        # Sequence lengths
        self.seq_len = 60
        self.label_len = 30
        self.pred_len = 7
        
        # Model architecture
        self.enc_in = 5
        self.dec_in = 5
        self.c_out = 5
        self.d_model = 512
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.s_layers = [3, 2, 1]
        self.d_ff = 2048
        self.factor = 5
        self.padding = 0
        self.distil = True
        self.dropout = 0.05
        self.attn = 'prob'
        self.embed = 'timeF'
        self.activation = 'gelu'
        self.output_attention = False
        self.mix = True
        
        # Training settings (not used for prediction but needed for model init)
        self.num_workers = 0
        self.itr = 1
        self.train_epochs = 10
        self.batch_size = 32
        self.patience = 3
        self.learning_rate = 0.0001
        self.des = 'NEPSE_forecast'
        self.loss = 'mse'
        self.lradj = 'type1'
        self.use_amp = False
        self.inverse = False
        
        # GPU settings
        self.use_gpu = torch.cuda.is_available()
        self.gpu = 0
        self.use_multi_gpu = False
        self.devices = '0,1,2,3'
        self.device_ids = [0]
        
        # Prediction settings
        self.do_predict = True
        self.cols = None
        self.detail_freq = 'd'

def load_model(checkpoint_path, args):
    """Load a trained model from checkpoint"""
    exp = Exp_Informer(args)
    exp.model.load_state_dict(torch.load(checkpoint_path))
    exp.model.eval()
    return exp

def predict_future(model_path=None, pred_len=7, visualize=True):
    """
    Make predictions using a trained Informer model
    
    Args:
        model_path: Path to the trained model checkpoint
        pred_len: Number of days to predict
        visualize: Whether to plot the predictions
    """
    args = Args()
    args.pred_len = pred_len
    
    # Find the latest checkpoint if not specified
    if model_path is None:
        checkpoint_dir = args.checkpoints
        # Look for the most recent NEPSE checkpoint
        checkpoints = []
        for root, dirs, files in os.walk(checkpoint_dir):
            for file in files:
                if 'NEPSE' in root and file == 'checkpoint.pth':
                    checkpoints.append(os.path.join(root, file))
        
        if not checkpoints:
            raise FileNotFoundError("No trained NEPSE model found. Please train the model first.")
        
        # Use the most recent checkpoint
        model_path = max(checkpoints, key=os.path.getmtime)
        print(f"Using checkpoint: {model_path}")
    
    # Load the model
    print("Loading model...")
    exp = load_model(model_path, args)
    
    # Make predictions
    print(f"Making {pred_len}-day predictions...")
    setting = os.path.dirname(model_path).split('/')[-1]
    exp.predict(setting, load=True)
    
    # Load and visualize results
    results_path = f'./results/{setting}/real_prediction.npy'
    if os.path.exists(results_path):
        predictions = np.load(results_path)
        print(f"Predictions shape: {predictions.shape}")
        
        # Load the original data for comparison
        df = pd.read_csv(os.path.join(args.root_path, args.data_path))
        df['date'] = pd.to_datetime(df['date'])
        
        # Get the last date and create future dates
        last_date = df['date'].iloc[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=pred_len, freq='D')
        
        if visualize:
            # Plot predictions
            plt.figure(figsize=(15, 6))
            
            # Plot historical close prices (last 90 days)
            historical_days = min(90, len(df))
            plt.plot(df['date'].iloc[-historical_days:], 
                    df['close'].iloc[-historical_days:], 
                    label='Historical Close Price', 
                    color='blue', 
                    linewidth=2)
            
            # Plot predictions (close price is the last column)
            pred_close = predictions[0, :, -1]  # Get close price predictions
            plt.plot(future_dates, 
                    pred_close, 
                    label=f'{pred_len}-Day Forecast', 
                    color='red', 
                    linewidth=2, 
                    linestyle='--',
                    marker='o')
            
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('Close Price', fontsize=12)
            plt.title('NEPSE Stock Price Forecast', fontsize=14, fontweight='bold')
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            # Save the plot
            plot_path = f'./results/{setting}/forecast_plot.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {plot_path}")
            plt.show()
        
        # Print predictions
        print(f"\n{pred_len}-Day Forecast:")
        print("=" * 60)
        for i, (date, price) in enumerate(zip(future_dates, pred_close), 1):
            print(f"Day {i} ({date.strftime('%Y-%m-%d')}): ${price:.2f}")
        print("=" * 60)
        
        return predictions, future_dates
    else:
        print(f"Prediction results not found at {results_path}")
        return None, None

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NEPSE Stock Price Prediction')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to trained model checkpoint')
    parser.add_argument('--pred_len', type=int, default=7,
                        help='Number of days to predict (default: 7)')
    parser.add_argument('--no_plot', action='store_true',
                        help='Disable visualization')
    
    args = parser.parse_args()
    
    predict_future(
        model_path=args.model_path,
        pred_len=args.pred_len,
        visualize=not args.no_plot
    )
