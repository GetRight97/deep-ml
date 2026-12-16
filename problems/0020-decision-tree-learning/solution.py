import numpy as np
import math
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    #labels -метки классов [1, 1, 2, 5, 7, 8, 8]

    n = []
    K = len(labels) # получаем кол-во обьектов
    counts = Counter(labels) 
    # создаем словарь где ключ класс и значение это -
    #-количество обьектов этого класса
    # counter{1:2, 2:1, 5:1, 7:1, 8:2}
    for class_name, count in counts.items(): 
        #items() возвращает [(key, value),(key2, value2)]
        n.append(count) 
    p = [elem/K for elem in n] # list of comprehension
     #elem у нас количество обьектов конкретного класса

    #подставляем под формулу
    H = -sum(pi * np.log2(pi) for pi in p if pi > 0)
    return float(H)

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    # Your code here
    target_values = [row[target_attr] for row in examples]
    H_before = calculate_entropy(target_values)

    attr_values = set(row[attr] for row in examples)
    H_after = 0
    for value in attr_values:
        targets = []

        for row in examples:
            if row[attr] == value:
                targets.append(row[target_attr])

        weight = len(targets) / len(examples)
        H_after += weight * calculate_entropy(targets)
    
    gain = H_before - H_after

    return float(gain)
   
def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    # Your code here
    target_values = [row[target_attr] for row in examples]
    counts = Counter(target_values)
    
    max_count = max(counts.values())
    candidates = []

    for key, value in counts.items():
        if value == max_count:
            candidates.append(key)
    
    return min(candidates)

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    # Your code here
    
    target_values = [row[target_attr] for row in examples]

    # 1. Если все объекты одного класса
    if len(set(target_values)) == 1:
        return target_values[0]

    # 2. Если признаки закончились
    if not attributes:
        return majority_class(examples, target_attr)

    # 3. Ищем лучший признак
    best_gain = -1
    best_attr = None

    for attr in attributes:
        gain = calculate_information_gain(
            examples, attr, target_attr
        )

        if gain > best_gain:
            best_gain = gain
            best_attr = attr

    # 4. Создаём узел дерева
    tree = {best_attr: {}}

    # 5. Получаем уникальные значения лучшего признака
    attr_values = set(row[best_attr] for row in examples)

    # 6. Убираем использованный признак
    remaining_attrs = [
        attr for attr in attributes
        if attr != best_attr
    ]

    # 7. Создаём дочерние узлы
    for value in attr_values:

        subset = [
            row for row in examples
            if row[best_attr] == value
        ]

        subtree = learn_decision_tree(
            subset,
            remaining_attrs,
            target_attr
        )

        tree[best_attr][value] = subtree

    return tree


