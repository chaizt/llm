import os
import subprocess
import argparse


def start(dataset):
    """Execute train_model_classical.py commands for DeLTa training with rule-based features"""
    from dataset_config import dataset_params, default_params

    # Get dataset-specific parameters
    params = dataset_params.get(dataset, default_params)
    mds = params['mds']
    mls = params['mls']
    n_estimators_list = params['n_estimators']
    small_model = params.get('small_model', 'cart')

    # Create output directory
    output_dir = f"results/{dataset}"
    os.makedirs(output_dir, exist_ok=True)

    # Generate commands for all parameter combinations
    cmds = []
    for n_estimator in n_estimators_list:
        for md in mds:
            for ml in mls:
                # Generate rule files from run_randforest.py (assuming they exist)
                for tree_index in range(10):  # Assuming 10 trees were generated
                    classify_rule = f"model.llm_rule.{dataset}.tree_full_md{md}_ml{ml}_{tree_index}"

                    cmd_parts = [
                        'python', 'train_model_classical.py',
                        '--task_type', 'full',
                        '--small_model', small_model,
                        '--classify_rule', classify_rule,
                        '--dataset', dataset,
                        '--dataset_path', 'example_datasets',
                        '--seed_num', '1',
                        '--model_type', 'DeLTa',
                        '--gpu', '0',
                        '--cat_policy', 'ordinal',
                        '--save_npy', f'{output_dir}/RF_md{md}_ml{ml}_tree{n_estimator}_full_{small_model}_{tree_index}'
                    ]

                    log_file = f'{output_dir}/RF_md{md}_ml{ml}_tree{n_estimator}_{dataset}_shotfull_{tree_index}_{small_model}.log'
                    cmds.append((cmd_parts, log_file))

    # Execute commands sequentially
    for cmd_parts, log_file in cmds:
        try:
            print(f"Executing command: {' '.join(cmd_parts)} > {log_file}")
            result = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='ignore'
            )
            print(result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)

            # Save to log file
            with open(log_file, 'w', encoding='utf-8', errors='ignore') as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\nSTDERR:\n")
                    f.write(result.stderr)

            if result.returncode != 0:
                print(f"Command failed with return code {result.returncode}")

        except Exception as e:
            print(f"Command failed: {' '.join(cmd_parts)}\nError: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='bank', help='Dataset name to process')
    args = parser.parse_args()

    start(args.dataset)