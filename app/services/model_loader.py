import numpy as np
import pickle

def load_model_compatible(path):
    with open(path, 'rb') as f:
        model = pickle.load(f)
        
        # 如果是sklearn的tree对象，修复dtype兼容性问题
        if hasattr(model, 'tree_'):
            tree = model.tree_
            if hasattr(tree, 'nodes'):
                nodes = tree.nodes
                # 创建新的dtype，忽略缺失字段的兼容性问题
                dtypes = np.dtype([
                    ('left_child', '<i8'),
                    ('right_child', '<i8'),
                    ('feature', '<i8'),
                    ('threshold', '<f8'),
                    ('impurity', '<f8'),
                    ('n_node_samples', '<i8'),
                    ('weighted_n_node_samples', '<f8')
                ])
                
                # 转换数组为当前环境的dtype
                if nodes.dtype != dtypes:
                    nodes = np.array(nodes, dtype=dtypes)
                    tree.nodes = nodes
        
        return model