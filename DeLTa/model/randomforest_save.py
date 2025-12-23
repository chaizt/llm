from model.base import classical_methods
from copy import deepcopy
import os.path as ops
import pickle
import time
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.tree import export_text
import numpy as np


class RandomForestMethod(classical_methods):
    def __init__(self, args, is_regression):
        super().__init__(args, is_regression)
        assert (args.cat_policy != 'indices')
        self.selected = None
        self.selected_y = None

    def construct_model(self, model_config=None):
        if model_config is None:
            model_config = self.args.config['model']
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        print('self.is_regression:', self.is_regression)
        if self.is_regression:
            self.model = RandomForestRegressor(random_state=self.args.seed, n_estimators=self.args.n_estimators,
                                               max_depth=self.args.max_depth,
                                               max_leaf_nodes=self.args.max_leaf_nodes)  #
        else:
            self.model = RandomForestClassifier(random_state=self.args.seed, n_estimators=self.args.n_estimators,
                                                max_depth=self.args.max_depth, max_leaf_nodes=self.args.max_leaf_nodes)

    def fit(self, data, info, train=True, config=None):
        super().fit(data, info, train, config)
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return
        tic = time.time()

        # todo:1.  few shot data for cls
        if self.args.task_type == 'cls':
            X_train = self.N['train']
            y_train = self.y['train']

            def stratified_sample(X, y, num_shot, seed):
                saved_random_state = np.random.get_state()
                np.random.seed(seed)
                selected_indices = []

                unique_labels = np.unique(y)
                num_classes = len(unique_labels)

                base_shot = num_shot // num_classes
                last_shot = num_shot - (base_shot * (num_classes - 1))
                shots_per_class = [base_shot] * (num_classes - 1) + [last_shot]

                for label, class_shot in zip(unique_labels, shots_per_class):
                    class_indices = np.where(y == label)[0]
                    replace = True
                    selected = np.random.choice(class_indices, size=class_shot, replace=replace)
                    selected_indices.extend(selected.tolist())

                print('selected_indices:', selected_indices)
                np.random.set_state(saved_random_state)
                return X[selected_indices], y[selected_indices]

            X_sampled, y_sampled = stratified_sample(
                X_train,
                y_train,
                num_shot=self.args.shot,
                seed=self.args.few_shot_random_seed
            )
            self.selected = X_sampled
            self.selected_y = y_sampled
            print('X_sampled:', X_sampled.shape, X_sampled)
            print('y_sampled:', y_sampled.shape, y_sampled)
            self.model.fit(X_sampled, y_sampled)

        # todo:2.  low regime for reg
        elif self.args.task_type == 'reg':
            def regression_sample(X, y, num_shot, seed):
                saved_random_state = np.random.get_state()
                np.random.seed(seed)
                all_indices = np.arange(len(y))
                selected_indices = np.random.choice(all_indices, size=num_shot, replace=True)

                np.random.set_state(saved_random_state)
                print('regression_sample selected_indices:', selected_indices)
                return X[selected_indices], y[selected_indices]

            X_sampled, y_sampled = regression_sample(self.N['train'], self.y['train'], num_shot=self.args.shot,
                                                     seed=self.args.few_shot_random_seed)
            print('X_sampled:', X_sampled.shape, X_sampled)
            print('y_sampled:', y_sampled.shape, y_sampled)
            self.selected = X_sampled
            self.selected_y = y_sampled
            self.model.fit(X_sampled, y_sampled)

        # todo:3. full data
        elif self.args.task_type == 'full':
            self.selected = self.N['train']
            self.selected_y = self.y['train']
            self.model.fit(self.N['train'], self.y['train'])

        print('self.model:', self.model)

        # print tree rules
        for i, tree in enumerate(self.model.estimators_):
            print(f"Tree {i} rules:")
            tree_rules = export_text(tree)
            print(tree_rules)
            print("-" * 80)
        print('finished print tree')

        if not self.is_regression:
            y_val_pred = self.model.predict(self.N['val'])
            self.trlog['best_res'] = accuracy_score(self.y['val'], y_val_pred)
        else:
            y_val_pred = self.model.predict(self.N['val'])
            self.trlog['best_res'] = mean_squared_error(self.y['val'], y_val_pred, squared=False) * self.y_info['std']
        time_cost = time.time() - tic
        print('train time:', time_cost)
        with open(ops.join(self.args.save_path, 'best-val-{}.pkl'.format(self.args.seed)), 'wb') as f:
            pickle.dump(self.model, f)
        return time_cost

    def predict(self, data, info, model_name):
        test_start = time.time()
        N, C, y = data
        with open(ops.join(self.args.save_path, 'best-val-{}.pkl'.format(self.args.seed)), 'rb') as f:
            self.model = pickle.load(f)
        self.data_format(False, N, C, y)
        test_label = self.y_test

        if self.is_regression:
            test_logit = self.model.predict(self.N_test)
            train_logit = self.model.predict(self.selected)
        else:
            test_logit = self.model.predict_proba(self.N_test)
            train_logit = self.model.predict_proba(self.selected)
        test_ed = time.time()
        test_cost = test_ed - test_start
        print('test_logit:', test_logit.shape, test_logit.dtype, test_logit[0:5])
        print()
        data_dict = {
            'logit': test_logit,
            'label': test_label
        }
        np.save(self.args.save_npy, data_dict)
        print(f'test_logit save to {self.args.save_npy}')

        print()
        train_data_dict = {
            'logit': train_logit,
            'label': self.selected_y
        }
        np.save(self.args.save_npy + '_train', train_data_dict)
        print(f'train_logit save to {self.args.save_npy + "_train"}')

        if self.is_regression:
            print(self.y_info['policy'])
            print(self.y_info['std'])
        vres, metric_name = self.metric(test_logit, test_label, self.y_info)

        test_train = np.vstack([self.N_test, self.selected])
        print(self.N_test.shape)
        print(test_train.shape)
        return vres, metric_name, test_logit


# ==============================================================================
#  Main Execution Block (Fixed to include missing arguments)
# ==============================================================================
# ==============================================================================
#  Main Execution Block (Updated to fix num_policy error)
# ==============================================================================
if __name__ == '__main__':
    import argparse
    import os
    from model.lib.data import get_dataset

    parser = argparse.ArgumentParser()
    # Basic arguments
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, default='example_datasets')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=None)
    parser.add_argument('--max_leaf_nodes', type=int, default=None)

    # Missing arguments fixed here (包含刚才缺少的 num_policy):
    parser.add_argument('--num_nan_policy', type=str, default='mean')
    parser.add_argument('--cat_nan_policy', type=str, default='new')
    parser.add_argument('--normalization', type=str, default='standard')
    parser.add_argument('--cat_min_frequency', type=float, default=0.0)
    parser.add_argument('--num_policy', type=str, default='none')  # New! 修复报错关键点

    # Other configs
    parser.add_argument('--cat_policy', type=str, default='ordinal')
    parser.add_argument('--task_type', type=str, default='full')
    parser.add_argument('--shot', type=int, default=0)
    parser.add_argument('--few_shot_random_seed', type=int, default=42)
    parser.add_argument('--config', type=dict, default={})

    args = parser.parse_args()

    # 手动补全 config，防止 KeyError
    args.config = {'model': {}, 'fit': {'n_bins': 2}}

    # Setup save path
    args.save_path = os.path.join('results', args.dataset)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    # Construct filename
    filename = f"{args.dataset}_md{args.max_depth}_ml{args.max_leaf_nodes}_tree{args.n_estimators}"
    args.save_npy = os.path.join(args.save_path, filename)

    print(f"Running RandomForest generation script...")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {args.save_npy}")

    # Load data
    train_val_data, test_data, info = get_dataset(args.dataset, args.dataset_path)

    # Check regression
    is_regression = False
    if 'task_type' in info and info['task_type'] == 'regression':
        is_regression = True

    # Run model
    method = RandomForestMethod(args, is_regression=is_regression)
    method.construct_model()

    print("Starting training...")
    method.fit(train_val_data, info, train=True)

    print("Predicting and saving results...")
    method.predict(test_data, info, model_name='best-val')

    print("Done.")