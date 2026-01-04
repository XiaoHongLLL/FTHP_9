# tune_params_full.py
import argparse
import itertools
import numpy as np
import torch
import torch.optim as optim
import os
import pandas as pd
import time
import copy
import gc
from datetime import datetime

# Import project modules
import transformer.Constants as Constants
from preprocess.Dataset import get_dataloader
from transformer.Models import FlowMatchingTHP
from main import train_epoch, eval_epoch, prepare_dataloader

def get_full_search_space():
    """
    Refined Search Space for SOTA Results
    Focusing on fm_sigma, loss_lambda, and dropout to fix CRPS/Mode Collapse.
    """
    search_space = {
        # --- 1. Flow Sigma ---
        'fm_sigma': [0.5, 1.0, 1.5],

        # --- 2. Loss Lambda ---
        'loss_lambda': [0.1, 0.5, 1.0],

        # --- 3. Dropout ---
        'dropout': [0.1, 0.2, 0.3],

        # --- 4. Fixed Architecture ---
        'd_model': [128],            
        'd_inner_hid': [256],       
        'n_layers': [4],             
        'n_head': [4],
        'd_k': [16],
        'd_v': [16],
        
        # --- 5. Training Config ---
        'lr': [1e-4],
        'batch_size': [16],
        'solver_method': ['rk4']
    }
    return search_space

def run_single_experiment(opt, search_id, total_configs):
    """
    Run a single experiment configuration.
    """
    # Force garbage collection
    torch.cuda.empty_cache()
    gc.collect()

    print(f"\n" + "="*80)
    print(f"[Config {search_id+1}/{total_configs}] Starting...")
    print(f"  Params: Sigma={opt.fm_sigma} | Lambda={opt.loss_lambda} | Drop={opt.dropout}")
    print("="*80)


    if isinstance(opt.eval_quantile, int):
        opt.eval_quantile = torch.arange(opt.eval_quantile_step, 1.0, opt.eval_quantile_step, device=opt.device)

    # 1. Prepare Data
    trainloader, devloader, testloader, num_types = prepare_dataloader(opt)

    # 2. Init Model
    model = FlowMatchingTHP(num_types, opt)
    
    # Inject stats for denormalization
    model.mean_log_data = getattr(opt, 'mean_log_data', 0)
    model.var_log_data = getattr(opt, 'var_log_data', 1)
    model.mean_data = getattr(opt, 'mean_data', 1)
    model.to(opt.device)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epoch)

    best_loss = float('inf')
    best_acc = 0.0
    best_crps = float('inf')
    
    patience = 0
    max_patience = 8

    start_time = time.time()

    try:
        for epoch in range(1, opt.epoch + 1):
            # --- Train ---
            t_loss, t_fm, t_type = train_epoch(model, trainloader, optimizer, opt)
            
            # --- Validation (Loss) ---
            val_loss, val_acc = eval_epoch(model, devloader, False, opt)

            # --- Validation (Generation - CRPS) ---
            current_crps = float('inf')
            run_gen_eval = (epoch % 5 == 0) or (val_loss < best_loss) or (epoch > opt.epoch - 5)
            
            if run_gen_eval:
                # Reduce batch size temporarily to avoid OOM
                original_bs = opt.batch_size
                opt.batch_size = 1 
                
                # Reduce samples for speed
                eval_samples_backup = opt.n_samples
                opt.n_samples = 50 
                
                gen_metrics = eval_epoch(model, devloader, True, opt)
                
                # Restore params
                opt.batch_size = original_bs
                opt.n_samples = eval_samples_backup
                
                if gen_metrics and 'CRPS' in gen_metrics:
                    current_crps = gen_metrics['CRPS']
                    print(f"    [Gen Eval] CRPS: {current_crps:.4f} | CS: {gen_metrics.get('CS', 0):.4f}")

            print(f"    Ep {epoch} | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Best Loss: {best_loss:.4f}")

            # Early Stopping
            if val_loss < best_loss:
                best_loss = val_loss
                best_acc = val_acc
                patience = 0
            else:
                patience += 1

            # Track best CRPS
            if current_crps < best_crps:
                best_crps = current_crps

            if patience >= max_patience:
                print(f"    [Early Stop] No improvement for {max_patience} epochs.")
                break
            
            scheduler.step()
            
    except RuntimeError as e:
        if 'out of memory' in str(e):
            print(f"    [OOM ERROR] GPU Out of Memory! Skipping this config.")
            return None
        else:
            raise e

    duration = time.time() - start_time
    print(f"  -> Finished in {duration:.1f}s")
    print(f"  -> Result: Loss={best_loss:.4f}, Acc={best_acc:.4f}, CRPS={best_crps:.4f}")
    
    return {
        'loss': best_loss,
        'acc': best_acc,
        'crps': best_crps
    }

def main():
    parser = argparse.ArgumentParser()
    
    # Required paths
    parser.add_argument('-data', required=True)
    parser.add_argument('-normalize', type=str, default='log')
    
    # Defaults
    parser.add_argument('-d_model', type=int, default=128)
    parser.add_argument('-d_inner_hid', type=int, default=256)
    parser.add_argument('-n_head', type=int, default=4)
    parser.add_argument('-n_layers', type=int, default=4)
    parser.add_argument('-d_k', type=int, default=16)
    parser.add_argument('-d_v', type=int, default=16)
    parser.add_argument('-d_latent', type=int, default=16)
    parser.add_argument('-d_rnn', type=int, default=64)
    
    # Training defaults
    parser.add_argument('-epoch', type=int, default=40)
    parser.add_argument('-lr', type=float, default=1e-4)
    parser.add_argument('-loss_lambda', type=float, default=1.0)
    parser.add_argument('-batch_size', type=int, default=16)
    parser.add_argument('-dropout', type=float, default=0.1)
    
    # Flow defaults
    parser.add_argument('-fm_sigma', type=float, default=0.1)
    parser.add_argument('-solver_method', type=str, default='rk4')
    parser.add_argument('-solver_step_size', type=float, default=0.05)
    parser.add_argument('-n_samples', type=int, default=50)
    
    # Misc
    parser.add_argument('-seed', type=int, default=2023)
    parser.add_argument('-save_result_dir', type=str, default='./grid_search_results')
    parser.add_argument('-eval_quantile_step', type=float, default=0.05)
    parser.add_argument('-eval_quantile', type=int, default=-1) # Placeholder
    parser.add_argument('-scheduler', type=str, default='cosLR')
    parser.add_argument('-optimizer', type=str, default='adam')
    
    args, unknown = parser.parse_known_args()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Get Search Space
    search_space = get_full_search_space()
    
    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    total_configs = len(combinations)

    print(f"==================================================")
    print(f"  Grid Search Started")
    print(f"  Data Path: {args.data}")
    print(f"  Total Configs: {total_configs}")
    print(f"  Results Dir: {args.save_result_dir}")
    print(f"==================================================")
    
    if not os.path.exists(args.save_result_dir):
        os.makedirs(args.save_result_dir)
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    dataset_name = os.path.basename(args.data.rstrip('/'))
    csv_file = f"{args.save_result_dir}/search_{dataset_name}_{timestamp}.csv"
    
    results_list = []
    
    # 2. Loop
    for i, params in enumerate(combinations):
        current_opt = copy.deepcopy(args)
        
        # Override params
        for k, v in params.items():
            setattr(current_opt, k, v)
            
        metrics = run_single_experiment(current_opt, i, total_configs)
        
        if metrics:
            result_entry = params.copy()
            result_entry['best_val_loss'] = metrics['loss']
            result_entry['best_val_acc'] = metrics['acc']
            result_entry['best_val_crps'] = metrics['crps']
            
            results_list.append(result_entry)
            
            # Save to CSV
            df_new = pd.DataFrame(results_list)
            df_new.to_csv(csv_file, index=False)
            
    print(f"\nSearch Finished. Results saved to: {csv_file}")
    
    if len(results_list) > 0:
        df = pd.DataFrame(results_list)
        if 'best_val_crps' in df.columns:
            df_sorted = df.sort_values(by='best_val_crps', ascending=True)
            print("\nTop 5 Configs by CRPS:")
            print(df_sorted.head(5)[['fm_sigma', 'loss_lambda', 'dropout', 'best_val_crps', 'best_val_acc']].to_string(index=False))

if __name__ == '__main__':
    main()