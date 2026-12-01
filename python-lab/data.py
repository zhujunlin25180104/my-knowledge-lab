import json
import os

# 疾病的英文、中文名对应表
DISEASE_NAMES = {
    0: "上呼吸道感染 (URTI)",
    1: "支气管炎 (Bronchitis)",
    2: "肺炎 (Pneumonia)",
    3: "流感 (Influenza)",
    4: "过敏性鼻窦炎 (Allergic sinusitis)"
}

def load_dataset():
    # 获取项目根目录下的 data/ddxplus.js
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    js_path = os.path.join(base_dir, "data", "ddxplus.js")
    
    if not os.path.exists(js_path):
        raise FileNotFoundError(f"找不到 {js_path}，请确认上一步是否成功生成了 ddxplus.js")

    with open(js_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 截取 window.DDXPLUS = { ... }; 中的 JSON 部分
    json_str = content[content.find("{"):content.rfind("}")+1]
    data = json.loads(json_str)
    
    # 解析特征和疾病列表
    features = data["features"]
    diseases = data["diseases"]
    
    def decode_rows(rows):
        decoded = []
        for row in rows:
            # row 格式: [age, sex, disease_index, mask]
            age, sex, di, mask = row
            # 将 mask 翻译成 16 个特征的 0/1 状态
            evidences = {}
            for i, feat in enumerate(features):
                # 位移操作：取 mask 的第 i 位
                evidences[feat["k"]] = (mask >> i) & 1
            
            decoded.append({
                "age": age,
                "sex": sex,
                "label": diseases[di]["en"], # 例如 "URTI"
                "label_cn": diseases[di]["n"], # 例如 "上呼吸道感染"
                "evidences": evidences
            })
        return decoded

    train_data = decode_rows(data["train"])
    test_data = decode_rows(data["test"])
    
    return train_data, test_data, features, diseases

if __name__ == "__main__":
    print("正在加载数据...")
    try:
        train, test, features, diseases = load_dataset()
        print(f"\n加载成功！")
        print(f"训练集大小: {len(train)} 条")
        print(f"测试集大小: {len(test)} 条")
        print(f"特征数量: {len(features)} 个")
        
        print("\n--- 第一条训练数据预览 ---")
        sample = train[0]
        print(f"年龄: {sample['age']}, 性别: {'男' if sample['sex']==1 else '女'}")
        print(f"真实疾病: {sample['label_cn']}")
        print("症状特征 (1表示有，0表示无):")
        for k, v in sample['evidences'].items():
            if v == 1:
                # 找到对应的中文名
                feat_name = next(f['n'] for f in features if f['k'] == k)
                print(f"  - {feat_name} ({k}): 是")
                
    except Exception as e:
        print("\n出错了：", e)