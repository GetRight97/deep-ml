import numpy as np

def softmax(scores: list[float]) -> list[float]:
    scores_arr = np.array(scores, dtype=float)
    
    # 1. Вычитаем максимум ДО взятия экспоненты
    shifted_scores = scores_arr - np.max(scores_arr)
    ek = np.exp(shifted_scores)
    
    # 2. Считаем сумму один раз до цикла
    total_sum = np.sum(ek)
    soft = []
    
    for elem in range(len(scores_arr)):
        p = ek[elem] / total_sum
        soft.append(float(p))
        
    return soft


   
