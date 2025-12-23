import os
import subprocess
import argparse


def start(dataset):
    """Generate and execute train_model_classical.py commands for multiple parameter combinations"""
    # Dataset-specific parameters stored in a dictionary
    from dataset_config import dataset_params, default_params

    # Process only the specified dataset
    datasets = [dataset]

    # Iterate through target datasets
    for dataset in datasets:
        # Get parameters for current dataset or use defaults
        params = dataset_params.get(dataset, default_params)
        mds = params['mds']
        mls = params['mls']
        n_estimators_list = params['n_estimators']

        # Create output directory if it doesn't exist
        output_dir = f"results/{dataset}"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Generate commands for all parameter combinations (n_estimator/md/ml)
        cmds = []
        for n_estimator in n_estimators_list:
            for md in mds:
                for ml in mls:
                    # Build command to execute train_model_classical.py with current parameters
                    cmd_parts = [
                        'python', 'train_model_classical.py',
                        '--task_type', 'full',
                        '--n_estimators', str(n_estimator),
                        '--max_depth', str(md),
                        '--max_leaf_nodes', str(ml),
                        '--dataset', dataset,
                        '--dataset_path', 'example_datasets',
                        '--seed_num', '1',
                        '--model_type', 'RandomForest_save',
                        '--save_npy', f'{output_dir}/{dataset}_md{md}_ml{ml}_tree{n_estimator}'
                    ]

                    # Define log file path for command output
                    log_file = f'{output_dir}/{dataset}_md{md}_ml{ml}_tree{n_estimator}.log'
                    cmds.append((cmd_parts, log_file))

        # Execute all generated commands sequentially
        for cmd_parts, log_file in cmds:
            try:
                print(f"Executing command: {' '.join(cmd_parts)} > {log_file}")
                # 关键修改：添加 errors='ignore' 来忽略无法解码的字符
                result = subprocess.run(
                    cmd_parts,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='ignore'  # 👈 添加这一行！
                )
                print(result.stdout)
                if result.stderr:
                    print("STDERR:", result.stderr)
                # 保存输出到日志文件
                with open(log_file, 'w', encoding='utf-8', errors='ignore') as f:
                    f.write(result.stdout)
                    if result.stderr:
                        f.write("\nSTDERR:\n")
                        f.write(result.stderr)
                if result.returncode != 0:
                    print(f"Command failed with return code {result.returncode}")
                    raise subprocess.CalledProcessError(result.returncode, cmd_parts)
            except subprocess.CalledProcessError as e:
                print(f"Command failed: {' '.join(cmd_parts)}\nError: {e}")


if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='bank', help='Dataset name to process')
    args = parser.parse_args()

    # Entry point: start command generation and execution
    start(args.dataset)