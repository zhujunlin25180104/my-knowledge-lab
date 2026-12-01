import sys
import os
from collections import Counter

# 将当前路径加入环境变量，确保能正确导入同目录下的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import load_dataset
from bayes import train_bayes, infer_bayes
from tree import build_tree, predict

def format_tree_data(data):
    """将数据格式化为决策树需要的字典形式（包含年龄离散化）"""
    formatted = []
    for row in data:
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

def evaluate():
    print("=========== 疾病诊断系统评估开始 ===========")
    print("加载数据...")
    train_data, test_data, features_info, diseases_info = load_dataset()
    diseases_list = [d["en"] for d in diseases_info]
    
    # 1. 训练贝叶斯网络
    print("训练贝叶斯网络...")
    prior, cpt = train_bayes(train_data, features_info, diseases_list)
    
    # 2. 训练决策树
    print("训练决策树 (ID3)...")
    tree_train = format_tree_data(train_data)
    feature_keys = [f["k"] for f in features_info] + ["age_group", "sex"]
    tree = build_tree(tree_train, feature_keys, max_depth=4, min_leaf=8)
    
    # 3. 在 1000 条测试集上评估
    print(f"\n开始在测试集 ({len(test_data)} 条) 上进行诊断测试...")
    bayes_correct = 0
    tree_correct = 0
    total = len(test_data)
    
    for i, row in enumerate(test_data):
        true_label = row["label"]
        
        # --- 贝叶斯推理 ---
        # 传入所有 16 个证据特征（0和1都会传入）
        evidence_dict = row["evidences"]
        bayes_post = infer_bayes(evidence_dict, prior, cpt, diseases_list)
        bayes_pred = list(bayes_post.keys())[0] # 取概率最高的作为预测结果
        
        if bayes_pred == true_label:
            bayes_correct += 1
            
        # --- 决策树推理 ---
        age = row["age"]
        age_group = "<18" if age < 18 else ("18-40" if age <= 40 else ("41-60" if age <= 60 else ">60"))
        tree_feat = dict(row["evidences"])
        tree_feat["age_group"] = age_group
        tree_feat["sex"] = row["sex"]
        
        tree_pred, _ = predict(tree, {"features": tree_feat})
        
        if tree_pred == true_label:
            tree_correct += 1
            
        # 进度提示
        if (i+1) % 250 == 0:
            print(f"已评估 {i+1}/{total} 条数据...")
            
    print("\n" + "="*45)
    print("评估完成！对比结果如下：")
    print(f"贝叶斯网络 (Bayesian Network) 准确率: {(bayes_correct/total) * 100:.2f}%")
    print(f"决策树 (Decision Tree) 准确率:        {(tree_correct/total) * 100:.2f}%")
    print("="*45)
    print("\n【提示】可以尝试修改 tree.py 里 build_tree 的 max_depth 和 min_leaf 参数，重新运行看看准确率的变化！")

if __name__ == "__main__":
    evaluate()