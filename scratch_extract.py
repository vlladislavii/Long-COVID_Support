import numpy as np
import pickle
import os

try:
    labels = np.load('ml/data/labels.npy')
    windows = np.load('ml/data/windows.npy')
    print(f'Labels shape: {labels.shape}')
    print(f'Windows shape: {windows.shape}')
    
    # Find a window where risk_12h (index 0) is 1.0
    high_risk_idx = np.where(labels[:,0] == 1.0)[0]
    print(f'Found {len(high_risk_idx)} high risk windows.')
    
    if len(high_risk_idx) > 0:
        idx = high_risk_idx[0]
        print(f"Using window {idx}")
        # Save this window to replay it
        target_window = windows[idx]
        
        # Load normalizer to inverse transform
        with open('ml/data/normalizer.pkl', 'rb') as f:
            normalizer = pickle.load(f)
            
        # The window shape is (288, 8). The normalizer probably only scales the first 7 features
        # since the 8th is a missingness mask. Let's try to inverse transform
        # We need to know how the normalizer was written. Let's just dump the raw normalized values first
        print("Last 5 steps of normalized target window:")
        print(target_window[-5:, :])
        
        # Try inverse_transform if it's a standard sklearn scaler
        try:
            unscaled = normalizer.inverse_transform(target_window[:, :7])
            print("Unscaled last 5 steps:")
            print(unscaled[-5:, :])
            # Save it
            np.save('scratch_crash_window.npy', unscaled)
            print("Saved unscaled window to scratch_crash_window.npy")
        except Exception as e:
            print("Could not inverse transform:", e)
            
except Exception as e:
    print("Error:", e)
