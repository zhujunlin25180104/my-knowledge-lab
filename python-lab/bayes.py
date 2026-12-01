import math
from collections import defaultdict

# ---------------- 1. 模型训练（统计概率） ----------------

def train_bayes(train_data, features, diseases_list):
    """
    从数据中学习条件概率表 (CPT)
    采用拉普拉斯平滑（alpha=1），避免出现概率为 0 的极端情况
    """
    alpha = 1
    disease_counts = defaultdict(int)
    feature_counts = defaultdict(lambda: defaultdict(int))
    total_samples = len(train_data)

    for row in train_data:
        d = row["label"]
        disease_counts[d] += 1
        for f in features:
            fk = f["k"]
            if row["evidences"][fk] == 1:
                feature_counts[fk][d] += 1

    num_diseases = len(diseases_list)
    
    # 1. 疾病先验概率 P(Disease)
    prior = {d: (disease_counts[d] + alpha) / (total_samples + alpha * num_diseases) for d in diseases_list}
    
    # 2. 症状条件概率 P(Feature=1 | Disease)
    cpt = defaultdict(dict)
    for f in features:
        fk = f["k"]
        for d in diseases_list:
            # P(fk=1 | d)
            p1 = (feature_counts[fk][d] + alpha) / (disease_counts[d] + 2 * alpha)
            cpt[fk][d] = p1
            
    return prior, cpt

# ---------------- 2. 变量消元法（核心机制） ----------------

class Factor:
    def __init__(self, scope, table):
        self.scope = tuple(scope)  # 变量名元组，如 ('Disease', 'E_181')
        self.table = dict(table)   # 映射：变量取值的元组 -> 概率值

    def restrict(self, evidence):
        """固定证据：移除已观测的变量，只保留与观测值匹配的概率"""
        fixed = {k: v for k, v in evidence.items() if k in self.scope}
        if not fixed: return self
        
        remaining_scope = tuple(v for v in self.scope if v not in fixed)
        new_table = {}
        for vals, p in self.table.items():
            val_dict = dict(zip(self.scope, vals))
            if all(val_dict[k] == v for k, v in fixed.items()):
                new_vals = tuple(val_dict[v] for v in remaining_scope)
                new_table[new_vals] = p
        return Factor(remaining_scope, new_table)

    def multiply(self, other):
        """因子相乘：将两个因子连接起来，概率相乘"""
        common = [v for v in self.scope if v in other.scope]
        new_scope = self.scope + tuple(v for v in other.scope if v not in self.scope)
        new_table = defaultdict(float)

        for vals1, p1 in self.table.items():
            dict1 = dict(zip(self.scope, vals1))
            for vals2, p2 in other.table.items():
                dict2 = dict(zip(other.scope, vals2))
                if all(dict1[c] == dict2[c] for c in common):
                    merged = {**dict1, **dict2}
                    new_vals = tuple(merged[v] for v in new_scope)
                    new_table[new_vals] += p1 * p2
        return Factor(new_scope, new_table)

    def sum_out(self, variable):
        """求和消元：边缘化，把不需要的变量加总掉"""
        if variable not in self.scope: return self
        idx = self.scope.index(variable)
        new_scope = self.scope[:idx] + self.scope[idx+1:]
        new_table = defaultdict(float)
        for vals, p in self.table.items():
            new_vals = vals[:idx] + vals[idx+1:]
            new_table[new_vals] += p
        return Factor(new_scope, new_table)

# ---------------- 3. 推理引擎 ----------------

def infer_bayes(evidence_dict, prior, cpt, diseases_list):
    """
    根据观测到的证据（evidence_dict），推断疾病的后验概率。
    这里使用的是精确推理中的变量消元法。
    """
    # 1. 把先验 P(Disease) 变成一个因子
    prior_factor = Factor(["Disease"], {(d,): p for d, p in prior.items()})
    factors = [prior_factor]

    # 2. 把每个症状的 CPT 变成因子。这里只处理提供了证据的症状。
    for fk, val in evidence_dict.items():
        if fk in cpt:
            # 生成 P(Feature | Disease) 的因子表
            table = {}
            for d in diseases_list:
                p1 = cpt[fk][d]
                table[(d, 1)] = p1
                table[(d, 0)] = 1.0 - p1
            factors.append(Factor(["Disease", fk], table))

    # 3. 变量消元
    # 固定证据 (Restrict)
    factors = [f.restrict(evidence_dict) for f in factors]

    # 连乘 (Multiply) - 把所有因子乘起来得到一个包含 Disease 的大因子
    final_factor = factors[0]
    for f in factors[1:]:
        final_factor = final_factor.multiply(f)

    # 对 Disease 求和 (Sum out) - 为了计算归一化常数
    # 其实这里 final_factor 已经只剩下 Disease 作为 scope 了
    total_prob = sum(final_factor.table.values())

    # 4. 归一化，得到后验概率
    posteriors = {}
    for d in diseases_list:
        # 找 Disease = d 的概率
        prob = final_factor.table.get((d,), 0.0)
        posteriors[d] = prob / total_prob if total_prob > 0 else 0.0

    # 按概率降序排序
    return dict(sorted(posteriors.items(), key=lambda item: item[1], reverse=True))

# ---------------- 4. 本地测试 ----------------
if __name__ == "__main__":
    # 引入上一步写好的 data.py
    from data import load_dataset
    
    print("加载数据并训练贝叶斯网络...")
    train_data, test_data, features, diseases_info = load_dataset()
    diseases_list = [d["en"] for d in diseases_info]
    
    # 训练模型
    prior, cpt = train_bayes(train_data, features, diseases_list)
    print("训练完成！\n")
    
    # 构造一个虚构的病人证据：假设他有 鼻塞(E_181), 咽痛(E_97), 咳嗽(E_201), 乏力(E_88)
    patient_evidence = {
        "E_181": 1, 
        "E_97": 1, 
        "E_201": 1, 
        "E_88": 1
    }
    
    print("当前病人的症状 (Evidence):", patient_evidence)
    print("-" * 40)
    
    # 进行推理
    result = infer_bayes(patient_evidence, prior, cpt, diseases_list)
    
    print("贝叶斯网络推理结果 (后验概率):")
    for disease, prob in result.items():
        print(f"  {disease:20s}: {prob*100:.2f}%")