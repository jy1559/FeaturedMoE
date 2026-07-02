import os
import json
import pandas as pd
from collections import defaultdict

def analyze():
    base_dirs = {
        'fmoe_n4': '/workspace/FeaturedMoE/experiments/run/artifacts/results/fmoe_n4',
        'baseline_2': '/workspace/FeaturedMoE/experiments/run/artifacts/results/baseline_2'
    }
    
    report = {}

    for family, root_dir in base_dirs.items():
        family_data = {
            'results_count': 0,
            'special_metrics_count': 0,
            'datasets': set(),
            'models': set(),
            'model_name_inconsistencies': [],
            'runs': [],
            'special_metrics': []
        }
        
        if not os.path.exists(root_dir):
            print(f"Directory {root_dir} not found.")
            continue

        for root, dirs, files in os.walk(root_dir):
            if 'diag' in root:
                continue
            for file in files:
                if not file.endswith('.json'):
                    continue
                
                path = os.path.join(root, file)
                try:
                    with open(path, 'r') as f:
                        data = json.load(f)
                except:
                    continue
                
                if file.endswith('_special_metrics.json'):
                    family_data['special_metrics_count'] += 1
                    family_data['special_metrics'].append(data)
                else:
                    if all(k in data for k in ('model', 'dataset', 'trials')):
                        family_data['results_count'] += 1
                        family_data['datasets'].add(data['dataset'])
                        family_data['models'].add(data['model'])
                        
                        # Inconsistency check
                        if family == 'fmoe_n4' and 'FeaturedMoE_N3' in data['model']:
                            family_data['model_name_inconsistencies'].append(data['model'])
                        
                        # Process trials
                        best_mrr_val = -1
                        best_trial = None
                        ok, fail, oom = 0, 0, 0
                        
                        for trial in data['trials']:
                            status = trial.get('status', 'FAIL')
                            if status == 'OK':
                                ok += 1
                                mrr_val = trial.get('metrics', {}).get('val', {}).get('mrr@20', 0)
                                if mrr_val > best_mrr_val:
                                    best_mrr_val = mrr_val
                                    best_trial = trial
                            elif 'OOM' in str(trial.get('error', '')):
                                oom += 1
                            else:
                                fail += 1
                        
                        best_mrr_test = best_trial.get('metrics', {}).get('test', {}).get('mrr@20', 0) if best_trial else 0
                        lr = best_trial.get('config', {}).get('lr') if best_trial else None
                        
                        family_data['runs'].append({
                            'dataset': data['dataset'],
                            'model': data['model'],
                            'ok': ok, 'fail': fail, 'oom': oom,
                            'best_val_mrr': best_mrr_val,
                            'best_test_mrr': best_mrr_test,
                            'lr': lr
                        })
        
        report[family] = family_data

    # Formatting Report
    for family, data in report.items():
        print(f"--- Family: {family} ---")
        print(f"JSONs: {data['results_count']}, Special: {data['special_metrics_count']}")
        print(f"Datasets: {len(data['datasets'])}, Models: {len(data['models'])}")
        if data['model_name_inconsistencies']:
            print(f"Inconsistencies (N3 in n4): {set(data['model_name_inconsistencies'])}")
        else:
            print("No N3 naming inconsistencies found in fmoe_n4.")
        
        print("\nTop 8 dataset+model groups by best valid mrr@20:")
        df = pd.DataFrame(data['runs'])
        if not df.empty:
            top8 = df.sort_values('best_val_mrr', ascending=False).head(8)
            print(top8[['dataset', 'model', 'ok', 'fail', 'oom', 'best_val_mrr', 'best_test_mrr', 'lr']].to_string(index=False))
        
        print("\nSpecial Metrics Summary:")
        if data['special_metrics']:
            special_df = pd.DataFrame(data['special_metrics'])
            # Assuming structure has 'overall_seen_target' etc. directly or nested. 
            # This is a bit speculative on exact nest, but let's try common patterns
            processed_special = []
            for sm in data['special_metrics']:
                res = {'dataset': sm.get('dataset'), 'model': sm.get('model')}
                res['seen'] = sm.get('overall_seen_target', {}).get('mrr@20', 0)
                res['unseen'] = sm.get('overall_unseen_target', {}).get('mrr@20', 0)
                processed_special.append(res)
            ps_df = pd.DataFrame(processed_special)
            if not ps_df.empty:
                print(ps_df.sort_values('seen', ascending=False).head(6).to_string(index=False))
        
        if family == 'baseline_2':
            oom_examples = [r for r in data['runs'] if r['oom'] > 0]
            print("\nBaseline_2 OOM examples:")
            for e in oom_examples[:3]:
                print(f"Dataset: {e['dataset']}, Model: {e['model']}, OOM count: {e['oom']}")

    # Diag summary
    diag_meta_path = '/workspace/FeaturedMoE/experiments/run/artifacts/results/fmoe_n4/diag/meta.json'
    diag_csv_path = '/workspace/FeaturedMoE/experiments/run/artifacts/results/fmoe_n4/diag/tier_a_final/final_metrics.csv'
    
    print("\n--- Diag Summary (fmoe_n4) ---")
    if os.path.exists(diag_meta_path):
        print("diag/meta.json exists.")
    if os.path.exists(diag_csv_path):
        diag_df = pd.read_csv(diag_csv_path)
        print(f"diag rows: {len(diag_df)}")
        if 'top1_max_frac' in diag_df.columns:
            monopolized = diag_df.sort_values('top1_max_frac', ascending=False).head(3)
            print("Top monopolized nodes:")
            # Use node column if exists, else index
            node_col = 'node' if 'node' in diag_df.columns else diag_df.index.name if diag_df.index.name else 'index'
            print(monopolized[[node_col, 'top1_max_frac']] if node_col in monopolized.columns else monopolized[['top1_max_frac']])

analyze()
