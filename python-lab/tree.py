import math
from collections import Counter

# ---------------- 1. 数学工具：熵与信息增益 ----------------

def calc_entropy(labels):
    """计算一组标签的信息熵"""
    total = len(labels)
    if total == 0:
        return 0
    counts = Counter(labels)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def calc_info_gain(data, feature):
    """计算按某个特征划分数据后的信息增益"""
    total_entropy = calc_entropy([row["label"] for row in data])
    
    # 按特征的不同取值分组
    groups = {}
    for row in data:
        val = row["features"].get(feature)
        if val not in groups:
            groups[val] = []
        groups[val].append(row["label"])
        
    # 计算条件熵
    weighted_entropy = 0.0
    for val, labels in groups.items():
        prob = len(labels) / len(data)
        weighted_entropy += prob * calc_entropy(labels)
        
    return total_entropy - weighted_entropy

# ---------------- 2. 建树核心逻辑 (ID3) ----------------

def build_tree(data, features, max_depth=4, min_leaf=8, depth=0):
    """递归构建决策树"""
    labels = [row["label"] for row in data]
    counts = Counter(labels)
    
    # 找到当前节点最多的类别（作为叶子节点或回退答案）
    majority_label = counts.most_common(1)[0][0]
    
    node = {
        "label": majority_label, 
        "counts": dict(counts), 
        "n": len(data)
    }
    
    # 停止条件：纯度为100%、没有特征了、或达到最大深度
    if len(counts) == 1 or not features or (max_depth is not None and depth >= max_depth):
        return node
        
    best_gain = -1
    best_feature = None
    best_groups = None
    
    # 遍历所有特征，找信息增益最大的
    for f in features:
        # 过滤掉会导致样本过少的划分 (min_leaf)
        groups = {}
        for row in data:
            val = row["features"].get(f)
            groups.setdefault(val, []).append(row)
            
        if any(len(g) < min_leaf for g in groups.values()):
            continue
            
        gain = calc_info_gain(data, f)
        if gain > best_gain:
            best_gain = gain
            best_feature = f
            best_groups = groups
            
    if best_gain <= 0:
        return node
        
    # 把当前选中的特征记录在节点里，并去掉该特征继续向下建树
    node["feature"] = best_feature
    node["gain"] = best_gain
    node["children"] = {}
    
    remaining_features = [f for f in features if f != best_feature]
    
    for val, group_data in best_groups.items():
        node["children"][val] = build_tree(
            group_data, remaining_features, max_depth, min_leaf, depth + 1
        )
        
    return node

# ---------------- 3. 预测逻辑与规则提取 ----------------

def predict(node, sample, path=None):
    """根据样本特征在树上走一条路径，遇到未知分支则回退到当前多数类"""
    if path is None:
        path = []
        
    # 如果是叶子节点，返回结果
    if "feature" not in node:
        return node["label"], path
        
    feature = node["feature"]
    val = sample["features"].get(feature)
    
    # 如果该样本的特征取值在训练集中没见过，触发回退机制
    if val not in node["children"]:
        path.append(f"{feature}={val} (未知，回退到多数类)")
        return node["label"], path
        
    path.append(f"{feature}={val}")
    return predict(node["children"][val], sample, path)

def print_tree(node, features_dict, indent=""):
    """打印出 IF-THEN 规则，方便查看"""
    if "feature" not in node:
        return f" => 【诊断: {node['label']}】 (样本数: {node['n']})"
        
    feature = node["feature"]
    feat_name = features_dict.get(feature, feature)
    result = ""
    for val, child in node["children"].items():
        branch = f"  {indent}├── 如果 {feat_name} == {val}:\n"
        result += branch + print_tree(child, features_dict, indent + "│   ")
    return result

# ---------------- 4. 本地测试 ----------------
if __name__ == "__main__":
    from data import load_dataset
    
    print("加载数据并格式化...")
    train_data, _, features_info, _ = load_dataset()
    feature_keys = [f["k"] for f in features_info]
    
    # 格式化数据给 ID3 使用
    def format_data(data):
        formatted = []
        for row in data:
            # 把年龄离散化，比如分成几个阶段
            age = row["age"]
            age_group = "<18" if age < 18 else ("18-40" if age <= 40 else ("41-60" if age <= 60 else ">60"))
            
            feat_dict = dict(row["evidences"])
            feat_dict["age_group"] = age_group
            feat_dict["sex"] = row["sex"]
            
            formatted.append({
                "features": feat_dict,
                "label": row["label"]
            })
        return formatted
        
    train_formatted = format_data(train_data)
    
    # 我们加入年龄和性别作为额外特征
    all_features = feature_keys + ["age_group", "sex"]
    
    print("正在训练 ID3 决策树 (预剪枝: max_depth=4, min_leaf=8)...")
    tree = build_tree(train_formatted, all_features, max_depth=4, min_leaf=8)
    
    print("\n--- 决策树生成的知识规则 (部分) ---")
    print(print_tree(tree, {f["k"]: f["n"] for f in features_info}))
    
    # 测试和贝叶斯完全一样的病人
    patient_evidence = {
        "E_181": 1, 
        "E_97": 1, 
        "E_201": 1, 
        "E_88": 1,
        "age_group": "18-40",
        "sex": 1
    }
    sample = {"features": patient_evidence}
    
    print("\n" + "="*40)
    print("当前病人的症状:", patient_evidence)
    print("-" * 40)
    
    result, path = predict(tree, sample)
    print("决策树推理路径:")
    for step in path:
        print("  ->", step)
    print(f"\n决策树诊断结果: 【{result}】")