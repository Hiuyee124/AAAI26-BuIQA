import os
import json
from sklearn.cluster import KMeans
# import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor

pid = os.getpid()  # 获取当前进程ID
cpu_affinity = [76,77,78]  # 限制在CPU 0和1上运行
os.sched_setaffinity(pid, cpu_affinity) 

def cluster(score):
    classX = {} # 分别聚类，从小到大每个差值不大于0.01
    classID = {}
    class_id = 0
    for id in score:
        mark = 1
        for c in classX:
            for i in classX[c]:
                if abs(score[id]-i)<0.07:
                    classX[c].append(score[id])
                    classID[c].append(id)
                    mark = 0
                    break

        if mark:
            classX[class_id]=[score[id]]
            classID[class_id]=[id]
            class_id+=1
    return classID
   
def hard_cluster(k,X):
    classID = {}
    dis = 1/k
    for id in X:
        c = X[id]
        mark = 1
        for i in range(k):
            if dis*i<=c<=dis*(i+1):
                if str(i) not in classID:
                    classID[str(i)]=[]
                classID[str(i)].append(id)
                mark=0
                break
        if mark:
            classID[str(k-1)].append(id)
    return classID


def my_kmeans(k,X):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    v = np.array(list(X.values())).reshape(-1, 1)
    k = np.array(list(X.keys())).reshape(-1, 1)
    kmeans.fit(v)  # 训练模型
    labels = kmeans.labels_  # 获取聚类标签
    # centers = kmeans.cluster_centers_  # 获取聚类中心
    # sse = kmeans.inertia_  # 获取SSE
    classID = {}
    for i in range(len(k)):
        if str(labels[i]) not in classID:
            classID[str(labels[i])]=[]
        classID[str(labels[i])].append(int(k[i]))

    # 返回聚类标签，聚类中心和SSE
    return classID


def process_file(file_name, dir, results, k):
    with open(os.path.join("/mnt/dev/BQA/dataset/burstSR/Score",dir, file_name), 'r') as file:
        data = json.load(file)
    for img_name in data:
        results[img_name] = data[img_name]
        for i in range(len(data[img_name])):
            score = data[img_name][i]["score"]
            classID = my_kmeans(k, score)
            results[img_name][i]["group"] = classID

def main(dir, k):
    results = {}
    for file_name in os.listdir(os.path.join("/mnt/dev/BQA/dataset/burstSR/Score",dir)):
        if file_name.startswith("result_EBSR_new_") or file_name.startswith("result_EBSR_val"):
            with open(os.path.join("/mnt/dev/BQA/dataset/burstSR/Score",dir, file_name), 'r') as file:
                data = json.load(file)
                for img_name in data:
                    results[img_name] = data[img_name]
                    for i in range(len(data[img_name])):
                        score = data[img_name][i]["score"]
                        classID = my_kmeans(k, score)
                        # classID = hard_cluster(k,score)
                        results[img_name][i]["group"] = classID

    output_file = f'result_{dir}_group_{str(k)}.json'
    with open(output_file, 'w') as file:
        json.dump(results, file, indent=2)
    print(f"Results saved to {output_file}")

def target_group():
    results = {}
    with open("/home/liangxiaoye/workspace/BQA/code/BQA/utils/result_EBSR_num_group_4.json", 'r') as file:
        data = json.load(file)
        for img_name in data:
            results[img_name] = []
            for i in range(len(data[img_name])):
                ref_num = data[img_name][i]["ref_num"]
                score = data[img_name][i]["score"]
                group = data[img_name][i]["group"]
                # classID = hard_cluster(k,score)
                pass
                sorted_keys = sorted(group, key=lambda k: score[group[k][0]],reverse=False)
                tar_g = []
                for k in range(len(score)):
                    for g in group:
                        if str(k+1) in group[g]:
                            tar_g.append(3-int(g))
                group = list(group.values())
                for g in group:
                    for j in range(len(g)):
                        g[j] = int(g[j])
                        g[j] =  g[j] if g[j] < ref_num else g[j] - 1 
                results[img_name].append({
                    "ref_num":ref_num,
                    "score": score,
                    "group": group,
                    "tar_g": tar_g
                })

    output_file = f'result_EBSR_tar_group_4.json'
    with open(output_file, 'w') as file:
        json.dump(results, file, indent=2)
    print(f"Results saved to {output_file}")


target_group()